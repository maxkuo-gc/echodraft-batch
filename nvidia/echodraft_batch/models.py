"""Load Qwen3-ASR and an EchoDraft head in bfloat16, with the decoder layers written out for batches."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRForConditionalGeneration
from qwen_asr.core.transformers_backend.processing_qwen3_asr import Qwen3ASRProcessor
from safetensors.torch import load_file

from .kernels import gate, normalize_and_rotate, rms_norm

PROMPT = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>"
          "<|im_end|>\n<|im_start|>assistant\n")
AUDIO, ENDS = 151676, (151643, 151645)


def join(*layers):
    """Stack the weights of several linear layers that read the same input. The layers then point into the joined weight,
    so no memory is added."""
    weight = torch.cat([layer.weight.data for layer in layers])
    start = 0
    for layer in layers:
        rows = layer.weight.shape[0]
        layer.weight.data = weight[start : start + rows]
        start += rows
    return weight


class Target:
    """Qwen3-ASR. All methods take one row per token, so a batch needs no padding in the linear layers."""

    def __init__(self, folder):
        model = Qwen3ASRForConditionalGeneration.from_pretrained(folder, dtype=torch.bfloat16)
        self.model = model.cuda().eval().requires_grad_(False)
        self.processor = Qwen3ASRProcessor.from_pretrained(folder)
        self.encoder, self.lm = self.model.thinker.audio_tower, self.model.thinker.model
        self.layers, self.words = self.lm.layers, self.lm.embed_tokens.weight
        attention = self.layers[0].self_attn
        self.dim = attention.head_dim
        self.heads = attention.q_proj.out_features // self.dim
        self.kv_heads = attention.k_proj.out_features // self.dim
        self.width = self.words.shape[1]
        self.qkv = [join(l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj) for l in self.layers]
        self.gate_up = [join(l.mlp.gate_proj, l.mlp.up_proj) for l in self.layers]
        for conv in (self.encoder.conv2d1, self.encoder.conv2d2, self.encoder.conv2d3):
            conv.to(memory_format=torch.channels_last)  # the convolutions take 13% less time on an RTX 4060
        torch.cuda.empty_cache()
        self.cos, self.sin = self.angles(1024)
        ids = self.processor(text=[PROMPT], audio=[torch.zeros(32000).numpy()], return_tensors="pt")["input_ids"][0].tolist()
        first, last = ids.index(AUDIO), len(ids) - 1 - ids[::-1].index(AUDIO)
        self.before, self.after = (torch.tensor(x, device="cuda") for x in (ids[:first], ids[last + 1 :]))
        self.prefix = self.read_prefix()

    def angles(self, positions):
        """Tables for normalize_and_rotate, which computes x * cos + (x with its halves swapped) * sin."""
        angle = torch.arange(positions, device="cuda").float()[:, None] * self.lm.rotary_emb.inv_freq.float().cuda()[None]
        cos, sin = angle.cos(), angle.sin()
        return torch.cat([cos, cos], -1).bfloat16(), torch.cat([-sin, sin], -1).bfloat16()

    def norm(self, layer, x):
        return rms_norm(x, layer.weight, layer.variance_epsilon)

    def queries_keys_values(self, i, x, position):
        """x (tokens, width). Returns q (tokens, heads, dim), k (tokens, kv_heads, dim) and v (tokens, kv_heads * dim)."""
        layer = self.layers[i]
        y = F.linear(self.norm(layer.input_layernorm, x), self.qkv[i])
        a, b = self.heads * self.dim, (self.heads + self.kv_heads) * self.dim
        rotated = [normalize_and_rotate(part, norm.weight, norm.variance_epsilon, self.cos, self.sin, position, self.dim)
                   for part, norm in ((y[:, :a], layer.self_attn.q_norm), (y[:, a:b], layer.self_attn.k_norm))]
        return *rotated, y[:, b:]

    def finish_layer(self, i, x, attended):
        """The rest of a layer after attention: output projection and feed-forward."""
        layer = self.layers[i]
        x = x + layer.self_attn.o_proj(attended)
        return x + layer.mlp.down_proj(gate(F.linear(self.norm(layer.post_attention_layernorm, x), self.gate_up[i])))

    def choose(self, hidden):
        return (hidden @ self.words.T).argmax(-1)

    @torch.inference_mode()
    def read_prefix(self, keep=None):
        """Keys and values of the tokens before the audio, the same for every segment: (layers, 2, 1, kv_heads, n, dim)."""
        n = len(self.before)
        x, position = F.embedding(self.before, self.words), torch.arange(n, device="cuda")
        out = torch.empty(len(self.layers), 2, 1, self.kv_heads, n, self.dim, dtype=torch.bfloat16, device="cuda")
        kept = []
        for i in range(len(self.layers)):
            q, k, v = self.queries_keys_values(i, x, position)
            out[i, 0, 0], out[i, 1, 0] = k.transpose(0, 1), v.view(n, self.kv_heads, self.dim).transpose(0, 1)
            q = q.transpose(0, 1).reshape(1, self.kv_heads, -1, self.dim)
            mask = torch.ones(n, n, dtype=torch.bool, device="cuda").tril().repeat(self.heads // self.kv_heads, 1)
            y = F.scaled_dot_product_attention(q, out[i, 0], out[i, 1], attn_mask=mask)
            x = self.finish_layer(i, x, y.reshape(self.heads, n, self.dim).transpose(0, 1).reshape(n, -1))
            if keep and i + 1 in keep:
                kept.append(x)
        return (out, kept) if keep else out

    def verify(self, ids, position, keys, values, seen, keep):
        """Run (slots, n) new tokens, the first of each slot at position (slots,). Their keys and values are written to
        the slots' own places; attention looks at the first `seen` places.

        Two query heads share one key head. They are passed to attention as extra rows of the same head, which keeps the
        memory-efficient kernel of PyTorch; with enable_gqa and a mask PyTorch falls back to one that is three times slower."""
        slots, n = ids.shape
        at = position[:, None] + torch.arange(n, device="cuda")
        index = at[:, None, :, None].expand(slots, self.kv_heads, n, self.dim)
        mask = (torch.arange(seen, device="cuda")[None, None] <= at[:, :, None])[:, None]
        mask = mask.repeat(1, 1, self.heads // self.kv_heads, 1)
        x, kept = F.embedding(ids.view(-1), self.words), {}
        for i in range(len(self.layers)):
            q, k, v = self.queries_keys_values(i, x, at.view(-1))
            keys[i].scatter_(2, index, k.view(slots, n, self.kv_heads, self.dim).transpose(1, 2))
            values[i].scatter_(2, index, v.reshape(slots, n, self.kv_heads, self.dim).transpose(1, 2))
            q = q.view(slots, n, self.heads, self.dim).transpose(1, 2).reshape(slots, self.kv_heads, -1, self.dim)
            y = F.scaled_dot_product_attention(q, keys[i][:, :, :seen], values[i][:, :, :seen], attn_mask=mask)
            y = y.reshape(slots, self.heads, n, self.dim).transpose(1, 2).reshape(slots * n, -1)
            x = self.finish_layer(i, x, y)
            if i + 1 in keep:
                kept[i + 1] = x.view(slots, n, -1)
        x = self.norm(self.lm.norm, x)
        return self.choose(x).view(slots, n), x.view(slots, n, -1), kept


class EchoDraft:
    """One cross-attention block that reads Qwen's own states of the audio and guesses the next tokens in a chain."""

    def __init__(self, folder, target, vocab=None):
        c = json.loads((Path(folder) / "config.json").read_text())
        assert c["memory"] == "deep" and c["carry"] == "post" and c["blocks"] == 1, "unsupported EchoDraft head"
        same = c["head_dim"] == target.dim and c["rope_theta"] == target.lm.config.rope_theta
        assert same, "the head belongs to another model"
        self.heads, self.kv_heads, self.dim, self.eps = c["heads"], c["kv_heads"], c["head_dim"], c["eps"]
        self.middle, self.memory_layer = tuple(c["middle"]), c["memory_layer"]
        self.keep = tuple(sorted({*self.middle, self.memory_layer}))
        w = {k.removeprefix("blocks.0."): v.cuda() for k, v in load_file(Path(folder) / "model.safetensors").items()}
        ids = w.pop("vocab_ids", None)
        self.w = {k.removesuffix(".weight"): v.bfloat16() for k, v in w.items()}
        self.gate_up = torch.cat([self.w.pop("gate"), self.w.pop("up")])
        # A guess only has to be ranked among the tokens the draft may write; a short list makes guessing cheaper.
        # A token outside the list is never guessed, and Qwen still decides every token.
        self.ids = torch.tensor(json.loads(Path(vocab).read_text()), device="cuda") if vocab else ids
        assert self.ids is not None, "this head has no token list of its own; pass vocab"
        self.target, self.words = target, target.words[self.ids]

    def memory(self, states, position):
        """Keys and values of the audio from layer memory_layer. states (tokens, width). Returns two (tokens, kv_heads, dim)."""
        x = rms_norm(states, self.w["nm"], self.eps) if "nm" in self.w else states
        k = normalize_and_rotate(F.linear(x, self.w["k"]), self.w["kn"], self.eps, self.target.cos, self.target.sin,
                                 position, self.dim)
        return k, F.linear(x, self.w["v"]).view(-1, self.kv_heads, self.dim)

    def guess(self, states, token, position, keys, values, mask, count):
        """states (rows, 1 + middle, width) where token (rows,) was chosen, position (rows,) of token. Returns (rows, count)."""
        w, t, rows, out = self.w, self.target, len(token), []
        middle = F.rms_norm(states[:, 1:], states.shape[-1:], eps=self.eps)
        x = F.linear(torch.cat([states[:, :1], middle], 1).flatten(1), w["fuse"])
        for j in range(count):
            x = x + F.linear(F.embedding(token, t.words), w["we"])
            q = F.linear(rms_norm(x, w["n1"], self.eps), w["q"])
            q = normalize_and_rotate(q, w["qn"], self.eps, t.cos, t.sin, position + j, self.dim)
            y = F.scaled_dot_product_attention(q.view(rows, self.kv_heads, -1, self.dim), keys, values, attn_mask=mask)
            x = x + F.linear(y.reshape(rows, -1), w["o"])
            h = gate(F.linear(rms_norm(x, w["n2"], self.eps), self.gate_up))
            x = rms_norm(x + F.linear(h, w["down"]), w["post_norm"], self.eps)
            token = self.ids[(x @ self.words.T).argmax(-1)]
            out.append(token)
        return torch.stack(out, 1)
