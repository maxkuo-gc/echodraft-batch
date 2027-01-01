"""Encode audio, read the prompts and make the first guesses for a group of segments, as one CUDA Graph per shape.

Linear layers see one row per real token of the whole group. Attention needs a grid of segments by positions, so the rows
are placed into the grid before it and collected after it. Rows and grid cells that a group does not use point to a spare
row or cell at the end."""
import torch
import torch.nn.functional as F

from .eagle3 import Eagle3

# (segments, positions of the longest one, tokens of the whole group). Segments are at most 30 seconds, 390 audio tokens.
SHAPES = tuple((segments, longest, tokens)
               for segments, longest in ((24, 64), (16, 96), (16, 128), (12, 192), (8, 288), (6, 416))
               for tokens in (768, 1536) if tokens <= segments * longest)
SINGLE = tuple((1, longest, longest) for longest in (64, 96, 128, 160, 192, 256, 320, 416))  # one segment at a time
CHUNK, PER_CHUNK = 100, 13  # mel frames and tokens per second of audio


def audio_tokens(samples):
    """How many tokens the encoder makes of a recording with this many samples."""
    frames = samples // 160
    return frames // CHUNK * PER_CHUNK + (frames % CHUNK + 7) // 8


class MelSpectrogram:
    """Log-mel features of several recordings at once, equal to those of each recording on its own."""

    def __init__(self, extractor):
        self.window = torch.hann_window(400, device="cuda")
        self.filters = torch.tensor(extractor.mel_filters, dtype=torch.float32, device="cuda").T

    def __call__(self, audios):
        """Returns (segments, 128, frames), zero after the end of a segment, and the number of frames of each segment."""
        frames = [len(a) // 160 for a in audios]
        padded = torch.zeros(len(audios), max(map(len, audios)) + 400).pin_memory()
        for row, audio in zip(padded, audios):  # reflect 200 samples at both ends
            audio, n = torch.from_numpy(audio), len(audio)
            row[:200], row[200 : 200 + n], row[200 + n : 400 + n] = audio[1:201].flip(0), audio, audio[-201:-1].flip(0)
        power = torch.stft(padded.cuda(non_blocking=True), 400, 160, window=self.window, center=False,
                           return_complex=True).abs().square()
        mel = (self.filters @ power).clamp(min=1e-10).log10()
        inside = torch.arange(mel.shape[2])[None] < torch.tensor(frames)[:, None]
        inside = inside.cuda(non_blocking=True)[:, None]
        loudest = mel.masked_fill(~inside, -1e9).amax((1, 2), keepdim=True)
        return (torch.maximum(mel, loudest - 8) + 4) / 4 * inside, frames


class PromptGraphs:
    def __init__(self, target, draft, guesses, shapes=SHAPES):
        self.t, self.draft, self.guesses = target, draft, guesses
        self.mel = MelSpectrogram(target.processor.feature_extractor)
        self.start, self.tail = len(target.before), len(target.after)
        self.after = F.embedding(target.after, target.words)
        self.graphs, self.pool = {}, None
        t = target
        per_cell = len(t.layers) * 2 * t.kv_heads * t.dim
        # One graph runs at a time and its result is copied out at once, so all shapes share one block of keys and values.
        cache = torch.zeros(per_cell * max(g * (p + self.start) for g, p, _ in shapes), dtype=torch.bfloat16, device="cuda")
        for shape in shapes:
            segments, longest, tokens = shape
            size = per_cell * segments * (longest + self.start)
            inputs = dict(
                features=torch.zeros(tokens, t.encoder.conv_out.weight.shape[0], dtype=torch.bfloat16, device="cuda"),
                cache=cache[:size].view(len(t.layers), 2, segments, t.kv_heads, longest + self.start, t.dim),
                **{k: v.cuda() for k, v in self.index([], shape).items()})
            for _ in range(2):  # the first runs compile kernels and allocate, which a graph cannot record
                self.body(inputs, shape)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                outputs = self.body(inputs, shape)
            self.pool = self.pool or graph.pool()
            self.graphs[shape] = graph, inputs, outputs

    def index(self, counts, shape):
        """Where every token of a group goes. counts: audio tokens per segment."""
        segments, longest, tokens = shape
        audio_cells, cells = longest - self.tail, longest
        lengths = [c + self.tail for c in counts]
        starts = [sum(lengths[:i]) for i in range(len(lengths))]

        def fill(parts, size, spare):
            return torch.cat([*parts, torch.full((size - sum(map(len, parts)),), spare)])

        return dict(
            counts=torch.tensor(counts + [1] * (segments - len(counts))),
            audio_to_grid=fill([torch.arange(c) + i * audio_cells for i, c in enumerate(counts)], tokens, segments * audio_cells),
            audio_to_row=fill([torch.arange(c) + s for c, s in zip(counts, starts)], tokens, tokens),
            after_to_row=fill([torch.arange(self.tail) + s + c for c, s in zip(counts, starts)], segments * self.tail, tokens),
            row_to_grid=fill([torch.arange(n) + i * cells for i, n in enumerate(lengths)], tokens, segments * cells),
            position=fill([torch.arange(n) + self.start for n in lengths], tokens, 0),
            last_row=fill([torch.tensor([s + n - 1]) for s, n in zip(starts, lengths)], segments, 0),
            last_to_row=fill([torch.tensor([s + n - 1]) for s, n in zip(starts, lengths)], segments, tokens),
            first_row=fill([torch.tensor([s]) for s in starts], segments, 0))

    def body(self, x, shape):
        """Everything after the convolutions. Returns the first token of each segment, and the draft's memory and guesses."""
        t, (segments, longest, tokens) = self.t, shape
        cells = longest - self.tail
        used = (torch.arange(cells, device="cuda")[None] < x["counts"][:, None])[:, None, None]

        def to_grid(rows, where, width, heads):
            grid = torch.zeros(segments * width + 1, rows.shape[-1], dtype=rows.dtype, device="cuda")
            return grid.index_copy_(0, where, rows)[:-1].view(segments, width, heads, -1).transpose(1, 2)

        def from_grid(grid, where):
            grid = grid.transpose(1, 2).reshape(-1, grid.shape[1] * grid.shape[3])
            return grid[where.clamp(max=len(grid) - 1)]

        # The audio encoder: every token of a segment attends to the whole segment.
        h, where = x["features"], x["audio_to_grid"]
        heads = t.encoder.layers[0].self_attn.num_heads
        for layer in t.encoder.layers:
            a, y = layer.self_attn, layer.self_attn_layer_norm(h)
            q, k, v = (to_grid(p(y), where, cells, heads) for p in (a.q_proj, a.k_proj, a.v_proj))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=used.expand(segments, 1, cells, cells))
            h = h + a.out_proj(from_grid(y, where))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        audio = t.encoder.proj2(t.encoder.act(t.encoder.proj1(t.encoder.ln_post(h))))

        # The prompt: audio tokens, then the tokens after the audio. The tokens before it were read once, in target.prefix.
        h = torch.zeros(tokens + 1, t.width, dtype=torch.bfloat16, device="cuda").index_copy_(0, x["audio_to_row"], audio)
        h = h.index_copy_(0, x["after_to_row"], self.after.repeat(segments, 1))[:-1]
        cache, where, share = x["cache"], x["row_to_grid"], t.heads // t.kv_heads
        cache[:, :, :, :, : self.start] = t.prefix
        causal = torch.ones(longest, self.start + longest, dtype=torch.bool, device="cuda").tril(self.start)
        causal = causal.repeat(share, 1)[None, None]
        end, kept, embedded = x["counts"] + self.tail - 1, {}, h
        for i in range(len(t.layers)):
            q, k, v = t.queries_keys_values(i, h, x["position"])
            cache[i, 0, :, :, self.start :] = to_grid(k.flatten(1), where, longest, t.kv_heads)
            cache[i, 1, :, :, self.start :] = to_grid(v, where, longest, t.kv_heads)
            if i + 1 < len(t.layers):
                q = to_grid(q.flatten(1), where, longest, t.heads).reshape(segments, t.kv_heads, share * longest, t.dim)
                y = F.scaled_dot_product_attention(q, cache[i, 0], cache[i, 1], attn_mask=causal)
                y = from_grid(y.reshape(segments, t.heads, longest, t.dim), where)
            else:  # only the last position of each segment is used from here on
                q = q[x["last_row"]].view(segments, t.kv_heads, share, t.dim)
                seen = torch.arange(self.start + longest, device="cuda")[None] <= end[:, None] + self.start
                y = F.scaled_dot_product_attention(q, cache[i, 0], cache[i, 1], attn_mask=seen[:, None, None].expand(-1, -1, share, -1))
                y, h = y.reshape(segments, -1), h[x["last_row"]]
            h = t.finish_layer(i, h, y)
            if self.guesses and i + 1 in self.draft.keep:
                kept[i + 1] = h
        last = t.norm(t.lm.norm, h)
        first = t.choose(last)
        if not self.guesses:
            return first, None, None, None

        d = self.draft
        if isinstance(d, Eagle3):
            return first, *self.eagle3(x, shape, embedded, [kept[i] for i in d.keep], first, end + self.start, to_grid)
        keys, values = d.memory(kept[d.memory_layer], x["position"])
        keys, values = (to_grid(z.flatten(1), where, longest, d.kv_heads)[:, :, :cells] for z in (keys, values))
        states = torch.stack([last, *(kept[layer][x["last_row"]] for layer in d.middle)], 1)
        mask = used.expand(segments, 1, d.heads // d.kv_heads, cells)
        return first, keys, values, d.guess(states, first, end + 1 + self.start, keys, values, mask, self.guesses)

    def eagle3(self, x, shape, embedded, aux, first, position, to_grid):
        """Keys and values of the whole prompt for the draft's own layer, and its first guesses. position: of the last token."""
        d, t, (segments, longest, _) = self.draft, self.t, shape
        following = torch.cat([embedded[1:], embedded[:2]])  # one spare row at the end
        following = following.index_copy_(0, x["last_to_row"], F.embedding(first, t.words))[:-1]
        hidden = d.fuse(aux)
        joined = d.join(following, hidden)
        cells = self.start + longest
        keys, values = (torch.zeros(segments, d.kv_heads, cells + self.guesses - 1, d.dim, dtype=torch.bfloat16, device="cuda")
                        for _ in range(2))
        before = d.keys_values(d.join(embedded[x["first_row"]], d.prefix_last.expand(segments, -1)),
                               torch.full((segments,), self.start - 1, device="cuda"))
        for grid, shared, one, rows in zip((keys, values), d.prefix, before, d.keys_values(joined, x["position"])):
            grid[:, :, : self.start - 1], grid[:, :, self.start - 1] = shared, one
            grid[:, :, self.start : cells] = to_grid(rows.flatten(1), x["row_to_grid"], longest, d.kv_heads)
        seen = torch.arange(cells + self.guesses - 1, device="cuda")[None] <= position[:, None]
        mask = seen[:, None, None].repeat(1, 1, d.heads // d.kv_heads, 1)

        def write(j, k, v):  # guessed tokens go behind the grid; their positions are in the rotation
            nonlocal mask
            if j:
                keys[:, :, cells + j - 1], values[:, :, cells + j - 1] = k, v
                mask = mask.clone()
                mask[..., cells + j - 1] = True
            return keys, values, mask

        return keys, values, d.guess(hidden[x["last_row"]], joined[x["last_row"]], position, write, self.guesses)

    def groups(self, counts):
        """Group segments from long to short, so that lengths in a group are similar. Returns [(shape, segment numbers)]."""
        todo, out = sorted(range(len(counts)), key=lambda i: -counts[i]), []
        while todo:
            longest = min(p for _, p, _ in self.graphs if p >= counts[todo[0]] + self.tail)
            shapes = sorted((s for s in self.graphs if s[1] == longest), key=lambda s: s[2])
            size = total = 0
            while size < min(len(todo), shapes[-1][0]) and total + counts[todo[size]] + self.tail <= shapes[-1][2]:
                total += counts[todo[size]] + self.tail
                size += 1
            out.append((next(s for s in shapes if s[2] >= total), todo[:size]))
            todo = todo[size:]
        return out

    def convolutions(self, audios):
        """Mel features and the convolutions, which work on one-second chunks. Returns one row per audio token."""
        e = self.t.encoder
        mel, frames = self.mel(audios)
        chunks = -(-mel.shape[2] // CHUNK)
        mel = F.pad(mel.bfloat16(), (0, chunks * CHUNK - mel.shape[2]))
        used = torch.tensor([i * chunks + c for i, n in enumerate(frames) for c in range(-(-n // CHUNK))])
        pieces = mel.view(len(audios), 128, chunks, CHUNK).transpose(1, 2).reshape(-1, 1, 128, CHUNK)
        pieces = pieces[used.cuda(non_blocking=True)].to(memory_format=torch.channels_last)
        stem = lambda p: F.gelu(e.conv2d3(F.gelu(e.conv2d2(F.gelu(e.conv2d1(p))))))
        out = torch.cat([stem(p) for p in pieces.split(24)])  # small groups keep the memory peak low
        at = 0
        for i, n in enumerate(frames):
            if n < CHUNK:  # the reference implementation does not pad a recording shorter than one second
                y = stem(mel[i : i + 1, None, :, :n])
                out[at, :, :, : y.shape[3]] = y[0]
            at += -(-n // CHUNK)
        tokens = [k for n in frames for k in [PER_CHUNK] * (n // CHUNK) + ([(n % CHUNK + 7) // 8] if n % CHUNK else [])]
        rows = torch.cat([torch.arange(k) + i * PER_CHUNK for i, k in enumerate(tokens)]).cuda(non_blocking=True)
        places = torch.cat([torch.arange(k) for k in tokens]).cuda(non_blocking=True)
        out = out.permute(0, 3, 1, 2).flatten(2).flatten(0, 1)[rows]
        return e.conv_out(out) + e.positional_embedding.positional_embedding[places].bfloat16()

    def run(self, shape, audios):
        """Queue the work for one group on the GPU without waiting for it. Returns one dict per segment."""
        graph, inputs, (first, keys, values, guesses) = self.graphs[shape]
        counts = [audio_tokens(len(a)) for a in audios]
        features = self.convolutions(audios)
        inputs["features"][: len(features)] = features
        index = self.index(counts, shape)
        packed = torch.cat(list(index.values())).pin_memory().cuda(non_blocking=True)
        for name, values_ in zip(index, packed.split([len(v) for v in index.values()])):
            inputs[name].copy_(values_)
        graph.replay()
        host = torch.empty(len(first), dtype=torch.long).pin_memory()
        host.copy_(first, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        first, out = first.clone(), []
        guesses = guesses.clone() if self.guesses else None
        for i, c in enumerate(counts):
            length = self.start + c + self.tail
            segment = dict(cache=inputs["cache"][:, :, i, :, :length].clone(), length=length, token=first[i], host=(host, done, i))
            if self.guesses:
                size = length if isinstance(self.draft, Eagle3) else c
                segment.update(audio=size, keys=keys[i, :, :size].clone(), values=values[i, :, :size].clone(), guesses=guesses[i])
            out.append(segment)
        return out
