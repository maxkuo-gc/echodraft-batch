"""EAGLE-3 with post-norm, for comparison, in the same engine as EchoDraft: 8 bits, joined matrix products, no padding.

Its decoder layer attends to its own keys and values of every earlier position, prompt included. Each position reads the
target's layers 2, 14 and 25 and the embedding of the token that follows. The keys and values of guessed tokens are
replaced by those from the target's states when the target has read the tokens."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .models import DTYPE

norm = mx.fast.rms_norm


class Eagle3:
    def __init__(self, folder, target, vocab, bits=8):
        c = json.loads((Path(folder) / "config.json").read_text())
        assert c["fc_norm"] and c["norm_output"] and not c["norm_before_fc"] and c["num_hidden_layers"] == 1, "unsupported head"
        self.t, self.dim, self.eps, self.theta, self.bits = target, c["head_dim"], c["rms_norm_eps"], c["rope_theta"], bits
        self.heads, self.kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
        self.keep = tuple(c["eagle_aux_hidden_state_layer_ids"])
        w = {k.removeprefix("midlayer.").removesuffix(".weight"): v for k, v in mx.load(str(Path(folder) / "model.safetensors")).items()}
        w = {k: v.astype(DTYPE) for k, v in w.items() if k not in ("d2t", "lm_head")}
        q, k, v = (w[f"self_attn.{p}_proj"] for p in "qkv")
        joined = dict(fc=[w["fc"]], qkv=[q, k, v], kv=[k, v], q=[q], out=[w["self_attn.o_proj"]],
                      gate_up=[w["mlp.gate_proj"], w["mlp.up_proj"]], down=[w["mlp.down_proj"]])
        self.w = {name: mx.quantize(mx.concatenate(parts), group_size=64, bits=bits) for name, parts in joined.items()}
        self.aux_norms = [w[f"fc_norm.{i}"] for i in range(len(self.keep))]
        self.input_norm, self.hidden_norm = w["input_layernorm"], w["hidden_norm"]
        self.post_norm, self.norm = w["post_attention_layernorm"], w["norm"]
        e = target.embed
        self.ids = mx.array(json.loads(Path(vocab).read_text()))
        self.rows, self.quant = tuple(getattr(e, n)[self.ids] for n in ("weight", "scales", "biases")), dict(transpose=True, group_size=e.group_size, bits=e.bits)
        mx.eval(self.w, self.aux_norms, self.rows, self.input_norm, self.hidden_norm, self.post_norm, self.norm)
        self.read_prefix()

    def linear(self, x, name):
        return mx.quantized_matmul(x, *self.w[name], transpose=True, group_size=64, bits=self.bits)

    def rope(self, x, offset):
        return mx.fast.rope(x, self.dim, traditional=False, base=self.theta, scale=1.0, offset=offset)

    def join(self, following, hidden):
        """The input of the layer: the embedding of the following token next to the state of this position."""
        return mx.concatenate([norm(following, self.input_norm, self.eps), norm(hidden, self.hidden_norm, self.eps)], axis=-1)

    def fuse(self, aux):
        """aux: the raw outputs of the target's layers in keep. Their squares do not fit half precision."""
        return self.linear(mx.concatenate([norm(a.astype(mx.float32), n.astype(mx.float32), self.eps) for a, n in zip(aux, self.aux_norms)], axis=-1).astype(DTYPE), "fc")

    def split_heads(self, x, heads):
        """(..., n, heads * dim) -> (..., heads, n, dim)"""
        return x.reshape(*x.shape[:-1], heads, self.dim).swapaxes(-2, -3)

    def read_prefix(self):
        """Keys and values of the tokens before the audio. The last of them depends on the first audio token, so only its
        state is kept."""
        t = self.t
        ids = mx.array(t.tokenizer.build_prompt_tokens(5)[: t.audio_start])
        embedded = t.embed(ids[None])
        _, kept = t.run(embedded, 0, lambda i, k, v: (k, v), "causal", self.keep)
        hidden = self.fuse(kept)
        k, v = mx.split(self.linear(self.join(embedded[:, 1:], hidden[:, :-1]), "kv"), 2, axis=-1)
        self.prefix = self.rope(self.split_heads(k, self.kv_heads), 0), self.split_heads(v, self.kv_heads)
        self.prefix_last = hidden[:, -1:]
        mx.eval(self.prefix, self.prefix_last)

    def read_prompts(self, embedded, aux, spans, first):
        """Keys and values of whole prompts, and what the first guess starts from. embedded, aux: (1, rows, width) of all
        segments in one row; spans: the rows of each segment; first: the first token of each segment."""
        t, start = self.t, self.t.audio_start
        starts = mx.array([a for a, _ in spans])
        nexts = t.embed(first)
        following = mx.concatenate([part for i, (a, b) in enumerate(spans) for part in (embedded[0, a + 1 : b], nexts[i : i + 1])])
        hidden = self.fuse(aux)[0]
        joined = self.join(following, hidden)
        k, v = mx.split(self.linear(joined, "kv"), 2, axis=-1)
        before = self.join(embedded[0, starts], mx.broadcast_to(self.prefix_last[0], (len(spans), embedded.shape[-1])))
        bk, bv = mx.split(self.linear(before, "kv"), 2, axis=-1)
        out = []
        for i, (a, b) in enumerate(spans):
            keys = mx.concatenate([self.rope(self.split_heads(bk[None, i : i + 1], self.kv_heads), start - 1),
                                   self.rope(self.split_heads(k[None, a:b], self.kv_heads), start)], axis=2)
            values = mx.concatenate([self.split_heads(bv[None, i : i + 1], self.kv_heads), self.split_heads(v[None, a:b], self.kv_heads)], axis=2)
            out.append(dict(draft_keys=mx.concatenate([self.prefix[0], keys], axis=2)[0],
                            draft_values=mx.concatenate([self.prefix[1], values], axis=2)[0], hidden=hidden[b - 1], joined=joined[b - 1]))
        return out


class Eagle3Slots:
    """What the draft keeps per slot: keys and values at the slot's own positions, and where its next guess starts."""

    def __init__(self, draft, count, width, size):
        d = self.draft = draft
        shape = (count, d.kv_heads, size, d.dim)
        self.k, self.v = mx.zeros(shape, dtype=DTYPE), mx.zeros(shape, dtype=DTYPE)
        self.hidden, self.joined = mx.zeros((count, width), dtype=DTYPE), mx.zeros((count, 2 * width), dtype=DTYPE)

    def ensure(self, need):
        if need > self.k.shape[2]:
            add = -(-(need - self.k.shape[2]) // 128) * 128
            grow = lambda a: mx.concatenate([a, mx.zeros((*a.shape[:2], add, a.shape[3]), dtype=a.dtype)], axis=2)
            self.k, self.v = grow(self.k), grow(self.v)

    def fill(self, slot, segment, _):
        n = segment["draft_keys"].shape[1]
        self.ensure(n)
        self.k[slot, :, :n], self.v[slot, :, :n] = segment["draft_keys"], segment["draft_values"]
        self.hidden[slot], self.joined[slot] = segment["hidden"], segment["joined"]

    def write(self, k, v, position):
        b, heads, n, d = k.shape
        index = mx.broadcast_to((position[:, None] + mx.arange(n)[None])[:, None, :, None], (b, heads, n, d))
        self.k, self.v = mx.put_along_axis(self.k, index, k, axis=2), mx.put_along_axis(self.v, index, v, axis=2)

    def read(self, chosen, accepted, kept, position):
        """Store the keys and values of the tokens the target has just read. kept: (slots, n, width) per layer; position: of
        the first of them. Rows after the accepted ones are wrong; the next guesses overwrite them or the mask hides them."""
        d = self.draft
        hidden = d.fuse(kept)
        joined = d.join(d.t.embed(chosen), hidden)
        k, v = mx.split(d.linear(joined, "kv"), 2, axis=-1)
        self.write(d.rope(d.split_heads(k, d.kv_heads), position), d.split_heads(v, d.kv_heads), position)
        row = mx.arange(chosen.shape[0])
        self.hidden, self.joined = hidden[row, accepted], joined[row, accepted]

    def guess(self, _, position, count):
        """position: of the token chosen last, which the target has not read; the chain starts one position before it.

        The keys and values of guessed tokens are only needed by the next guesses of the same round. They stay in a small
        array of their own, because writing them to the cache would copy the whole cache at every step."""
        d, b, out = self.draft, len(position), []
        at = np.asarray(position) - 1
        self.ensure(int(at.max()) + count + 2)
        cuts = [d.heads * d.dim, (d.heads + d.kv_heads) * d.dim]
        hidden, joined = self.hidden[:, None], self.joined[:, None]
        seen, share = int(at.max()) + 1, d.heads // d.kv_heads
        keys, values = self.k[:, :, :seen], self.v[:, :, :seen]
        mask = None
        if (at != at[0]).any():
            mask = mx.where(mx.arange(seen)[None] <= mx.array(at)[:, None], 0.0, -1e9).astype(DTYPE)[:, None, None]
        turned = keys.swapaxes(-1, -2)
        token = tail_k = tail_v = None
        for j in range(count):
            here = mx.array(at + j)
            if j:
                joined = d.join(d.t.embed(token)[:, None], hidden)
                q, k, v = mx.split(d.linear(joined, "qkv"), cuts, axis=-1)
                k, v = d.rope(d.split_heads(k, d.kv_heads), here), d.split_heads(v, d.kv_heads)
                tail_k, tail_v = (k, v) if j == 1 else (mx.concatenate([tail_k, k], axis=2), mx.concatenate([tail_v, v], axis=2))
            else:
                q = d.linear(joined, "q")
            q = d.rope(d.split_heads(q, d.heads), here)
            if j == 0:
                y = mx.fast.scaled_dot_product_attention(q, keys, values, scale=d.dim ** -0.5, mask=mask)
            else:
                q = q.reshape(b, d.kv_heads, share, d.dim) * d.dim ** -0.5
                scores = q @ turned
                if mask is not None:
                    scores = scores + mask
                weights = mx.softmax(mx.concatenate([scores, q @ tail_k.swapaxes(-1, -2)], axis=-1), axis=-1, precise=True)
                y = (weights[..., :seen] @ values + weights[..., seen:] @ tail_v).reshape(b, d.heads, 1, d.dim)
            hidden = hidden + d.linear(y.transpose(0, 2, 1, 3).reshape(b, 1, -1), "out")
            g, u = mx.split(d.linear(norm(hidden, d.post_norm, d.eps), "gate_up"), 2, axis=-1)
            hidden = norm(hidden + d.linear(nn.silu(g) * u, "down"), d.norm, d.eps)
            token = d.ids[mx.argmax(mx.quantized_matmul(hidden[:, 0], *d.rows, **d.quant), axis=-1)]
            out.append(token)
        return mx.stack(out, axis=1).astype(mx.int32)

    def take(self, rows):
        index = mx.array(rows)
        self.k, self.v, self.hidden, self.joined = self.k[index], self.v[index], self.hidden[index], self.joined[index]
