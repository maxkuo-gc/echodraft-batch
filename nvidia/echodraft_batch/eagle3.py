"""EAGLE-3 with post-norm, for comparison, in the same engine and with the same kernels as EchoDraft.

Its decoder layer attends to its own keys and values of every earlier position, prompt included. Each position reads the
target's layers 2, 14 and 25 and the embedding of the token that follows. The keys and values of guessed tokens are
replaced by those from the target's states when the target has read the tokens."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .kernels import gate, rms_norm, rotate


class Eagle3:
    def __init__(self, folder, target, vocab):
        c = json.loads((Path(folder) / "config.json").read_text())
        assert c["fc_norm"] and c["norm_output"] and not c["norm_before_fc"] and c["num_hidden_layers"] == 1, "unsupported head"
        self.t, self.dim, self.eps = target, c["head_dim"], c["rms_norm_eps"]
        self.heads, self.kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
        same = self.dim == target.dim and c["rope_theta"] == target.lm.config.rope_theta and c["hidden_size"] == target.width
        assert same, "the head belongs to another model"
        self.keep = tuple(c["eagle_aux_hidden_state_layer_ids"])
        w = {k.removeprefix("midlayer.").removesuffix(".weight"): v for k, v in load_file(Path(folder) / "model.safetensors").items()}
        w = {k: v.bfloat16().cuda() for k, v in w.items() if k not in ("d2t", "lm_head")}
        self.fc, self.out, self.down = w["fc"], w["self_attn.o_proj"], w["mlp.down_proj"]
        self.aux_norms = [w[f"fc_norm.{i}"] for i in range(len(self.keep))]
        self.input_norm, self.hidden_norm = w["input_layernorm"], w["hidden_norm"]
        self.post_norm, self.norm = w["post_attention_layernorm"], w["norm"]
        self.qkv = torch.cat([w["self_attn.q_proj"], w["self_attn.k_proj"], w["self_attn.v_proj"]])
        self.q, self.kv = self.qkv[: self.heads * self.dim], self.qkv[self.heads * self.dim :]
        self.gate_up = torch.cat([w["mlp.gate_proj"], w["mlp.up_proj"]])
        self.ids = torch.tensor(json.loads(Path(vocab).read_text()), device="cuda")
        self.words = target.words[self.ids]
        self.read_prefix()

    def join(self, following, hidden):
        """The input of the layer: the embedding of the following token next to the state of this position."""
        return torch.cat([rms_norm(following, self.input_norm, self.eps), rms_norm(hidden, self.hidden_norm, self.eps)], -1)

    def fuse(self, aux):
        """aux: the raw outputs of the target's layers in keep, each (rows, width)."""
        return F.linear(torch.cat([rms_norm(a, n, self.eps) for a, n in zip(aux, self.aux_norms)], -1), self.fc)

    def keys_values(self, joined, position):
        """Returns (rows, kv_heads, dim) twice."""
        y, a = F.linear(joined, self.kv), self.kv_heads * self.dim
        return rotate(y[:, :a], self.t.cos, self.t.sin, position, self.dim), y[:, a:].reshape(-1, self.kv_heads, self.dim)

    @torch.inference_mode()
    def read_prefix(self):
        """Keys and values of the tokens before the audio. The last of them depends on the first audio token, so only its
        state is kept."""
        t = self.t
        n = len(t.before)
        hidden = self.fuse(t.read_prefix(self.keep)[1])
        k, v = self.keys_values(self.join(F.embedding(t.before[1:], t.words), hidden[:-1]), torch.arange(n - 1, device="cuda"))
        self.prefix, self.prefix_last = (k.transpose(0, 1), v.transpose(0, 1)), hidden[-1:]

    def guess(self, hidden, joined, position, write, count):
        """Guess count tokens in a chain from the state (rows, width) and the layer input (rows, 2 * width) at position (rows,).

        write(j, k, v) stores the keys and values of step j (None for step 0, which are stored already) and returns the
        keys, the values and the mask to attend with."""
        t, rows, token, out = self.t, len(hidden), None, []
        a, b = self.heads * self.dim, (self.heads + self.kv_heads) * self.dim
        for j in range(count):
            if j:
                joined = self.join(F.embedding(token, t.words), hidden)
                y = F.linear(joined, self.qkv)
                k = rotate(y[:, a:b], t.cos, t.sin, position + j, self.dim)
                keys, values, mask = write(j, k, y[:, b:].reshape(rows, self.kv_heads, self.dim))
                q = y[:, :a]
            else:
                keys, values, mask = write(0, None, None)
                q = F.linear(joined, self.q)
            q = rotate(q, t.cos, t.sin, position + j, self.dim).view(rows, self.kv_heads, -1, self.dim)
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            hidden = hidden + F.linear(y.reshape(rows, -1), self.out)
            h = gate(F.linear(rms_norm(hidden, self.post_norm, self.eps), self.gate_up))
            hidden = rms_norm(hidden + F.linear(h, self.down), self.norm, self.eps)
            token = self.ids[(hidden @ self.words.T).argmax(-1)]
            out.append(token)
        return torch.stack(out, 1)
