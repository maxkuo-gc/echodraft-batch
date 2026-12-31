"""Load Qwen3-ASR (MLX, 8-bit) and an EchoDraft head."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_qwen3_asr.audio import compute_features
from mlx_qwen3_asr.load_models import load_model
from mlx_qwen3_asr.tokenizer import Tokenizer

DTYPE = mx.float16


class Joined:
    """Several quantized linear layers that read the same input, evaluated as one matrix product.

    The original layers are pointed at slices of the joined weights, so no memory is added."""

    def __init__(self, *layers):
        first = layers[0]
        self.group_size, self.bits = first.group_size, first.bits
        self.weights = [mx.concatenate([getattr(l, n) for l in layers]) for n in ("weight", "scales", "biases")]
        mx.eval(self.weights)
        ends = np.cumsum([l.weight.shape[0] for l in layers]).tolist()
        self.cuts = ends[:-1]
        for layer, a, b in zip(layers, [0, *self.cuts], ends):
            for name, joined in zip(("weight", "scales", "biases"), self.weights):
                setattr(layer, name, joined[a:b])
            mx.eval([layer.weight, layer.scales, layer.biases])

    def __call__(self, x):
        y = mx.quantized_matmul(x, *self.weights, transpose=True, group_size=self.group_size, bits=self.bits)
        return mx.split(y, self.cuts, axis=-1)


def attend(q, k, v, mask, by_matmul):
    """Grouped-query attention. q (B, heads, n, d), k and v (B, kv_heads, L, d), mask additive (B, 1, n, L).

    mx.fast evaluates up to 8 queries one by one, which is slow for a batch that verifies several tokens per row,
    so those calls use plain matrix products (by_matmul)."""
    b, heads, n, d = q.shape
    if not by_matmul:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=d ** -0.5, mask=mask)
    kv = k.shape[1]
    group = heads // kv
    scores = (q.reshape(b, kv, group * n, d) * d ** -0.5) @ k.swapaxes(-1, -2)
    if mask is not None:
        scores = scores + (mx.concatenate([mask] * group, axis=2) if n > 1 else mask)
    return (mx.softmax(scores, axis=-1, precise=True) @ v).reshape(b, heads, n, d)


def pools_of(reach, size):
    """Split the slots into two runs, so that attention over short segments does not cover the places of a long one.
    reach: places each slot needs; size: rows it sends. Returns [(first slot, last slot + 1, most rows, most places)]."""
    count = len(reach)
    pool = lambda a, b: (a, b, max(1, max(size[a:b])), max(1, max(reach[a:b])))
    cost = lambda a, b: (b - a) * max(reach[a:b]) if a < b else 0
    cut = min(range(1, count), key=lambda c: cost(0, c) + cost(c, count), default=count)
    if count < 3 or cost(0, cut) + cost(cut, count) > 0.85 * cost(0, count):
        return [pool(0, count)]
    return [pool(0, cut), pool(cut, count)]


class Target:
    """Qwen3-ASR with its decoder layers written out, so that a batch can write each row at its own position."""

    def __init__(self, folder):
        self.model, _ = load_model(str(folder), dtype=DTYPE)
        self.tokenizer = Tokenizer(str(folder))
        self.lm = self.model.model
        self.layers = self.lm.layers
        self.embed = self.lm.embed_tokens
        self.encoder = self.model.audio_tower
        self.rope_base = float(self.lm.rotary_emb.base)
        attention = self.layers[0].self_attn
        self.heads, self.kv_heads, self.head_dim = attention.num_heads, attention.num_kv_heads, attention.head_dim
        self.qkv = [Joined(l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj) for l in self.layers]
        self.gate_up = [Joined(l.mlp.gate_proj, l.mlp.up_proj) for l in self.layers]
        mx.clear_cache()
        audio = self.model.audio_token_id
        short, long = self.tokenizer.build_prompt_tokens(5), self.tokenizer.build_prompt_tokens(60)
        self.audio_start = short.index(audio)  # tokens before the audio; the same for every segment
        assert short[: self.audio_start] == long[: self.audio_start]

    def rope(self, x, offset):
        """x (B, n, heads, d) -> (B, heads, n, d), rotated. offset: an int, or one position per row."""
        return mx.fast.rope(x.transpose(0, 2, 1, 3), self.head_dim, traditional=False, base=self.rope_base, scale=1.0,
                            offset=offset)

    def feed_forward(self, i, x):
        layer = self.layers[i]
        gate, up = self.gate_up[i](layer.post_attention_layernorm(x))
        return x + layer.mlp.down_proj(nn.silu(gate) * up)

    def run(self, x, offset, store, mask, keep=(), by_matmul=False, pools=None):
        """x (B, n, width). store(i, k, v) writes layer i's keys and values and returns the ones to attend to.
        Returns the normalized last layer and the raw outputs of the layers in keep (1-based)."""
        b, n, _ = x.shape
        kept = []
        for i, layer in enumerate(self.layers):
            attention = layer.self_attn
            q, k, v = self.qkv[i](layer.input_layernorm(x))
            q = self.rope(attention.q_norm(q.reshape(b, n, self.heads, self.head_dim)), offset)
            k = self.rope(attention.k_norm(k.reshape(b, n, self.kv_heads, self.head_dim)), offset)
            k, v = store(i, k, v.reshape(b, n, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3))
            if pools and len(pools) > 1:
                y = mx.concatenate([attend(q[a:c], k[a:c, :, :far], v[a:c, :, :far], mask[a:c, :, :, :far], by_matmul) for a, c, _, far in pools])
            else:
                y = attend(q, k, v, mask, by_matmul)
            x = self.feed_forward(i, x + attention.o_proj(y.transpose(0, 2, 1, 3).reshape(b, n, -1)))
            if i + 1 in keep:
                kept.append(x)
            if i + 1 in (4, 14):  # let the GPU start while the rest of the graph is built
                mx.async_eval(x)
        return self.lm.norm(x), kept

    def choose(self, hidden):
        return mx.argmax(self.model.lm_head(hidden), axis=-1)

    def mel(self, audio):
        """16 kHz mono float32 -> log-mel (128, frames)."""
        features, length = compute_features(audio)
        return features[0, :, : int(length[0].item())].astype(DTYPE)


class EchoDraft(nn.Module):
    """One cross-attention block that reads Qwen's own states of the audio and guesses the next tokens in a chain."""

    def __init__(self, folder, target, vocab=None, bits=8):
        super().__init__()
        c = json.loads((Path(folder) / "config.json").read_text())
        assert c["memory"] == "deep" and c["carry"] == "post" and c["blocks"] == 1, "unsupported EchoDraft head"
        self.heads, self.kv_heads, self.head_dim = c["heads"], c["kv_heads"], c["head_dim"]
        self.middle, self.memory_layer, self.eps = tuple(c["middle"]), c["memory_layer"], c["eps"]
        self.rope_theta = c["rope_theta"]
        self.keep = tuple(sorted({*self.middle, self.memory_layer}))
        width, hidden = c["width"], c["hidden"]
        qk = self.heads * self.head_dim, self.kv_heads * self.head_dim
        self.fuse = nn.Linear((1 + len(self.middle)) * width, width, bias=False)
        self.we = nn.Linear(width, width, bias=False)
        self.n1, self.n2, self.nm = (nn.RMSNorm(width, eps=self.eps) for _ in range(3))
        self.q, self.k, self.v = nn.Linear(width, qk[0], bias=False), nn.Linear(width, qk[1], bias=False), nn.Linear(width, qk[1], bias=False)
        self.o = nn.Linear(qk[0], width, bias=False)
        self.qn, self.kn = nn.RMSNorm(self.head_dim, eps=self.eps), nn.RMSNorm(self.head_dim, eps=self.eps)
        self.gate, self.up = nn.Linear(width, hidden, bias=False), nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.post_norm = nn.RMSNorm(width, eps=self.eps)
        weights = mx.load(str(Path(folder) / "model.safetensors"))
        ids = weights.pop("vocab_ids", None)
        self.load_weights([(k.removeprefix("blocks.0."), v.astype(DTYPE)) for k, v in weights.items()], strict=True)
        if bits:
            nn.quantize(self, group_size=64, bits=bits,
                        class_predicate=lambda _, m: isinstance(m, nn.Linear) and m.weight.shape[1] % 64 == 0)
        mx.eval(self.parameters())
        # A guess only has to be ranked among the tokens the draft may write; a short list makes guessing cheaper.
        # A token outside the list is never guessed, and Qwen still decides every token.
        self._ids = mx.array(json.loads(Path(vocab).read_text())) if vocab else ids
        assert self._ids is not None, "this head has no token list of its own; pass vocab"
        e = target.embed
        self._rows = tuple(getattr(e, n)[self._ids] for n in ("weight", "scales", "biases"))
        self._quant = dict(transpose=True, group_size=e.group_size, bits=e.bits)
        self._embed = e
        mx.eval(self._rows)

    def memory(self, states, offset):
        """Keys and values of the audio, from layer memory_layer at the audio positions. states (1, n, width)."""
        x = self.nm(states)
        n = x.shape[1]
        k = self.kn(self.k(x).reshape(1, n, self.kv_heads, -1)).transpose(0, 2, 1, 3)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=offset)
        return k, self.v(x).reshape(1, n, self.kv_heads, -1).transpose(0, 2, 1, 3)

    def guess(self, states, token, position, k, v, mask, count):
        """states (B, 1 + middle, width) where token (B,) was chosen; position (B,) of token. Returns (B, count)."""
        b = states.shape[0]
        middle = mx.fast.rms_norm(states[:, 1:], None, self.eps)
        x = self.fuse(mx.concatenate([states[:, :1], middle], axis=1).reshape(b, -1))[:, None]
        out = []
        for j in range(count):
            x = x + self.we(self._embed(token)[:, None])
            q = self.qn(self.q(self.n1(x)).reshape(b, 1, self.heads, -1)).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=position + j)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask=mask)
            x = x + self.o(y.transpose(0, 2, 1, 3).reshape(b, 1, -1))
            h = self.n2(x)
            x = self.post_norm(x + self.down(nn.silu(self.gate(h)) * self.up(h)))
            token = self._ids[mx.argmax(mx.quantized_matmul(x[:, 0], *self._rows, **self._quant), axis=-1)]
            out.append(token)
        return mx.stack(out, axis=1).astype(mx.int32)
