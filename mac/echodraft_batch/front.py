"""Encode audio and read prompts for several segments at once, with the same results as one by one (up to rounding)."""
import mlx.core as mx
import mlx.nn as nn
import numpy as np


def conv3x3(layer, x):
    """A 3x3 convolution with stride 2 and padding 1 as matrix products, which run about twice as fast on an M5.

    Three neighbours in a row are contiguous in memory, so each row of the kernel reads them without a copy."""
    b, h, w, c = x.shape
    kernel = layer.weight.astype(x.dtype)
    out = kernel.shape[0]
    rows, cols = (h + 1) // 2, (w + 1) // 2
    padded = mx.contiguous(mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)]))
    line = (w + 2) * c
    total = 0
    for i in range(3):
        view = mx.as_strided(padded, (b, rows, cols, 3 * c), ((h + 2) * line, 2 * line, 2 * c, 1), i * line)
        total = total + view.reshape(-1, 3 * c) @ kernel[:, i].reshape(out, -1).T
    return (total + layer.bias.astype(x.dtype)).reshape(b, rows, cols, out)


def conv_stem(encoder, chunks, block=16):
    """chunks (N, 128, frames) -> (N, tokens, channels * bands)."""
    out = []
    for a in range(0, chunks.shape[0], block):
        x = nn.gelu(encoder.conv2d1(chunks[a : a + block, :, :, None]))
        x = nn.gelu(conv3x3(encoder.conv2d3, nn.gelu(conv3x3(encoder.conv2d2, x))))
        n, bands, tokens, channels = x.shape
        out.append(x.transpose(0, 2, 3, 1).reshape(n, tokens, channels * bands))
    return mx.concatenate(out)


def encode(encoder, mels):
    """mels: a list of (128, frames). Returns a list of (tokens, width).

    All one-second chunks go through the convolutions together. The linear layers read the tokens of every segment as
    one long row, and attention stays inside each segment's own 8-second windows, so nothing is padded."""
    config = encoder.config
    chunk = config.n_window * 2
    per_window = config.n_window_infer // chunk
    blocks, where, short = [], [], {}
    for index, mel in enumerate(mels):
        full, tail = divmod(mel.shape[1], chunk)
        if full == 0:  # shorter than one chunk: the reference implementation does not pad it
            short[index] = conv_stem(encoder, mel[None])[0]
            where.append(None)
            continue
        where.append((sum(x.shape[0] for x in blocks), full, (tail + 7) // 8))
        blocks.append(mel[:, : full * chunk].reshape(mel.shape[0], full, chunk).transpose(1, 0, 2))
        if tail:
            blocks.append(mx.pad(mel[:, full * chunk :], [(0, 0), (0, chunk - tail)])[None])
    stem = conv_stem(encoder, mx.concatenate(blocks)) if blocks else None
    tokens = stem.shape[1] if blocks else 0
    longest = max([tokens, *(x.shape[0] for x in short.values())])
    positions = encoder.embed_positions(longest).astype(mels[0].dtype)
    window = per_window * tokens if tokens else longest
    whole, partial, order = [], [], []
    for index in range(len(mels)):
        if where[index] is None:
            x = short[index]
            p = positions[: x.shape[0]]
        else:
            start, full, tail = where[index]
            x = stem[start : start + full].reshape(full * tokens, -1)
            p = mx.concatenate([positions[:tokens]] * full)
            if tail:
                x = mx.concatenate([x, stem[start + full, :tail]])
                p = mx.concatenate([p, positions[:tail]])
        x = encoder.conv_out(x) + p
        places = []
        for a in range(0, x.shape[0], window):
            part = x[a : a + window]
            group = whole if part.shape[0] == window else partial
            places.append((group is whole, len(group)))
            group.append(part)
        order.append(places)
    split = len(whole) * window
    ends = np.cumsum([x.shape[0] for x in partial]).tolist()
    spans = [(split + a, split + b) for a, b in zip([0, *ends[:-1]], ends)]
    x = mx.concatenate(whole + partial)
    heads, width = config.encoder_attention_heads, config.d_model
    size = width // heads

    def attention(q, k, v, a, b, count):
        q, k, v = (z[a:b].reshape(count, -1, heads, size).transpose(0, 2, 1, 3) for z in (q, k, v))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=size ** -0.5)
        return y.transpose(0, 2, 1, 3).reshape(b - a, width)

    limit = float(np.finfo(np.float16).max) - 1000
    for layer in encoder.layers:
        a = layer.self_attn
        h = layer.self_attn_layer_norm(x)
        q, k, v = a.q_proj(h), a.k_proj(h), a.v_proj(h)
        parts = [attention(q, k, v, 0, split, len(whole))] if whole else []
        parts += [attention(q, k, v, s, e, 1) for s, e in spans]
        x = x + a.out_proj(mx.concatenate(parts))
        x = mx.clip(x + layer.fc2(nn.gelu(layer.fc1(layer.final_layer_norm(x)))), -limit, limit)
    x = encoder.proj2(nn.gelu(encoder.proj1(encoder.ln_post(x))))
    pieces = lambda is_whole, i: x[i * window : (i + 1) * window] if is_whole else x[slice(*spans[i])]
    return [mx.concatenate([pieces(*p) for p in places]) for places in order]


class PromptReader:
    """Reads the prompts of several segments in one pass. The tokens before the audio are read once and reused."""

    def __init__(self, target):
        self.t = target
        self.prefix, self.draft = [], None

        def store(_, k, v):
            self.prefix.append((k, v))
            return k, v

        head = target.tokenizer.build_prompt_tokens(5)[: target.audio_start]
        target.run(target.embed(mx.array([head])), 0, store, "causal")
        mx.eval(self.prefix)

    def read(self, features, keep=()):
        """features: a list of (tokens, width). Returns one dict per segment and the first tokens (lazy array)."""
        t, start = self.t, self.t.audio_start
        rows, cuts = [], [0]
        for f in features:
            ids = t.tokenizer.build_prompt_tokens(f.shape[0])[start:]
            rows.append(mx.concatenate([f, t.embed(mx.array(ids[f.shape[0] :]))]))
            cuts.append(cuts[-1] + len(ids))
        x = embedded = mx.concatenate(rows)[None]
        spans = list(zip(cuts, cuts[1:]))
        last = mx.array([b - 1 for _, b in spans])
        n = x.shape[1]
        cache = [([], []) for _ in spans]
        kept = []

        def rotate(z):
            return mx.concatenate([t.rope(z[:, a:b], start) for a, b in spans], axis=2)

        def remember(i, k, v):
            for (a, b), (ks, vs) in zip(spans, cache):
                ks.append(mx.concatenate([self.prefix[i][0], k[:, :, a:b]], axis=2))
                vs.append(mx.concatenate([self.prefix[i][1], v[:, :, a:b]], axis=2))

        scale = t.head_dim ** -0.5
        for i, layer in enumerate(t.layers):
            a = layer.self_attn
            final = i + 1 == len(t.layers)
            q, k, v = t.qkv[i](layer.input_layernorm(x))
            k = rotate(a.k_norm(k.reshape(1, n, t.kv_heads, t.head_dim)))
            remember(i, k, v.reshape(1, n, t.kv_heads, t.head_dim).transpose(0, 2, 1, 3))
            q = a.q_norm(q.reshape(1, n, t.heads, t.head_dim))
            if not final:
                q = rotate(q)
                parts = [mx.fast.scaled_dot_product_attention(q[:, :, s:e], c[0][i], c[1][i], scale=scale, mask="causal")
                         for (s, e), c in zip(spans, cache)]
                y = mx.concatenate(parts, axis=2).transpose(0, 2, 1, 3).reshape(1, n, -1)
            else:  # only each segment's last position is used from here on
                q = t.rope(q[0, last][:, None], mx.array([start + e - s - 1 for s, e in spans]))
                parts = [mx.fast.scaled_dot_product_attention(q[j : j + 1], c[0][i], c[1][i], scale=scale)
                         for j, c in enumerate(cache)]
                y = mx.concatenate(parts).transpose(0, 2, 1, 3).reshape(len(spans), -1)
                x = x[0, last]
            x = t.feed_forward(i, x + a.o_proj(y))
            if i + 1 in keep:
                kept.append(x)
            if i + 1 in (4, 14):
                mx.async_eval(x)
        x = t.lm.norm(x)
        first = t.choose(x)
        out = [dict(keys=ks, values=vs, length=start + e - s, last=x[j], kept=[z[0, s:e] for z in kept], audio=f.shape[0])
               for j, ((s, e), (ks, vs), f) in enumerate(zip(spans, cache, features))]
        if self.draft is not None:  # EAGLE-3 reads the whole prompt
            for segment, extra in zip(out, self.draft.read_prompts(embedded, kept, spans, first)):
                segment.update(extra)
        return out, first
