"""EchoDraft-Full for a batch. The draft writes the whole utterance as soon as the prompt is read, with a probability for
every token and for its alternatives. Every pass ranks the candidates of all segments together and lets Qwen verify the most
probable ones, as many as this chip verifies well; EchoDraft has to guess token by token and gives every segment the same."""
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .engine import ENDS, Engine, Reader
from .models import DTYPE, attend, pools_of
from .plan import Plan, select

norm = mx.fast.rms_norm


class WholeHead:
    """The output layer of the draft, on layer 21 of the audio positions of several segments in one long row."""

    layer = 21

    def __init__(self, folder, target, bits=8):
        folder = Path(folder)
        c = json.loads((folder / "config.json").read_text())
        assert c["layer"] == self.layer and c["width"] == target.embed.weight.shape[1] * 32 // target.embed.bits, "the head belongs to another model"
        w = mx.load(str(folder / "model.safetensors"))
        ids, self.chinese = w.pop("vocab_ids"), set(json.loads((folder / "han_ids.json").read_text()))
        self.blocks, self.heads, self.kv_heads, self.dim = c["blocks"], c["heads"], c["kv_heads"], c["head_dim"]
        self.bits, self.joined = bits, {}
        for i in range(self.blocks):
            p = f"blocks.{i}."
            for name, parts in (("qkv", "qkv"), ("o", "o"), ("gu", ("gate", "up")), ("down", ("down",))):
                self.joined[p + name] = mx.quantize(mx.concatenate([w[f"{p}{k}.weight"] for k in parts]), group_size=64, bits=bits)
        drop = ("q", "k", "v", "o", "gate", "up", "down")
        self.w = {k: v for k, v in w.items() if not any(k.endswith(f".{x}.weight") for x in drop)}
        self.list = np.array(ids).astype(np.int32)
        self.index = {t: i for i, t in enumerate(self.list.tolist())}
        e = self.embed = target.embed
        self.rows = tuple(getattr(e, n)[mx.array(self.list)] for n in ("weight", "scales", "biases"))
        self.quant = dict(transpose=True, group_size=e.group_size, bits=e.bits)
        mx.eval(self.joined, self.w, self.rows)

    def linear(self, x, name):
        return mx.quantized_matmul(x, *self.joined[name], transpose=True, group_size=64, bits=self.bits)

    def norm(self, x, name):
        return norm(x, self.w[name + ".weight"], 1e-6)

    def column(self, scores, hidden):
        """Scores of one token in every frame of a segment."""

        def of(token):
            if token in self.index:
                return scores[:, self.index[token]].astype(np.float64)
            e = self.embed  # a token outside the list: score it on its own
            row = mx.quantized_matmul(hidden, e.weight[token : token + 1], e.scales[token : token + 1], e.biases[token : token + 1], **self.quant)
            return np.array(row[:, 0].astype(mx.float32)).astype(np.float64)

        return of

    def __call__(self, x, spans):
        """x (rows, width), spans: the rows of each segment. Returns lazy arrays: best token and its score, blank score, all scores."""
        h, d = self.norm(x, "inp"), self.dim
        n = h.shape[0]
        for i in range(self.blocks):
            p = f"blocks.{i}."
            q, k, v = mx.split(self.linear(self.norm(h, p + "n1"), p + "qkv"), [self.heads * d, (self.heads + self.kv_heads) * d], axis=-1)
            q, k = self.norm(q.reshape(n, self.heads, d), p + "qn"), self.norm(k.reshape(n, self.kv_heads, d), p + "kn")
            v, out = v.reshape(n, self.kv_heads, d), []
            for a, b in spans:
                turn = lambda z: mx.fast.rope(z[a:b].transpose(1, 0, 2)[None], d, traditional=False, base=1e6, scale=1.0, offset=0)
                y = mx.fast.scaled_dot_product_attention(turn(q), turn(k), v[a:b].transpose(1, 0, 2)[None], scale=d ** -0.5)
                out.append(y[0].transpose(1, 0, 2).reshape(b - a, -1))
            h = h + self.linear(mx.concatenate(out), p + "o")
            g, u = mx.split(self.linear(self.norm(h, p + "n2"), p + "gu"), 2, axis=-1)
            h = h + self.linear(nn.silu(g) * u, p + "down")
        h = self.norm(h, "out")
        scores = mx.quantized_matmul(h, *self.rows, **self.quant)
        first = mx.argmax(scores, axis=-1, keepdims=True)
        value = mx.take_along_axis(scores, first, axis=-1)
        rest = mx.put_along_axis(scores, first, mx.array(-mx.inf, scores.dtype), axis=-1)
        second = mx.argmax(rest, axis=-1, keepdims=True)
        blank = (h @ self.w["blank"] + self.w["bias"]).astype(mx.float32)[:, None]
        total = mx.logaddexp(mx.logsumexp(scores.astype(mx.float32), axis=-1, keepdims=True), blank)
        numbers = mx.concatenate([value.astype(mx.float32), mx.take_along_axis(scores, second, axis=-1).astype(mx.float32), blank, total], axis=-1)
        return numbers, mx.concatenate([first, second], axis=-1), scores, h


class Lanes:
    """Keys and values of the segments in flight, one lane each, and the pass that verifies their guesses."""

    def __init__(self, target, count, size=384):
        self.t, self.count, self.size = target, count, size
        shape = (count, target.kv_heads, size, target.head_dim)
        self.k = [mx.zeros(shape, dtype=DTYPE) for _ in target.layers]
        self.v = [mx.zeros(shape, dtype=DTYPE) for _ in target.layers]
        mx.eval(self.k, self.v)

    def ensure(self, need):
        if need > self.size:
            add = -(-(need - self.size) // 128) * 128
            grow = lambda a: mx.concatenate([a, mx.zeros((*a.shape[:2], add, a.shape[3]), dtype=a.dtype)], axis=2)
            self.k, self.v, self.size = [grow(a) for a in self.k], [grow(a) for a in self.v], self.size + add

    def fill(self, lane, segment):
        n = segment["length"]
        self.ensure(n)
        for i in range(len(self.k)):
            self.k[i][lane, :, :n], self.v[i][lane, :, :n] = segment["keys"][i][0], segment["values"][i][0]

    def take(self, lanes):
        rows = mx.array(lanes)
        self.k, self.v, self.count = [z[rows] for z in self.k], [z[rows] for z in self.v], len(lanes)

    def move(self, moves):
        """Put the keys and values of accepted paths that are not in a row behind the confirmed tokens. {lane: (position, cells)}"""
        if not moves:
            return
        # The few places are copied out first. Reading and writing the same array in one evaluation would copy all of it.
        parts = {lane: [[z[lane][:, mx.array([at + c for c in path])] for z in store] for store in (self.k, self.v)]
                 for lane, (at, path) in moves.items()}
        mx.eval(parts, self.k, self.v)
        for lane, (at, path) in moves.items():
            for store, part in zip((self.k, self.v), parts[lane]):
                for z, values in zip(store, part):
                    z[lane, :, at + 1 : at + 1 + len(path)] = values

    def step(self, position, sent):
        """One pass of Qwen. position (count,): of the last confirmed token of each lane; sent: {lane: [(token, parent cell,
        depth, _)]}, where the first is that token. Returns Qwen's choice after every token sent, lane by lane (lazy array)."""
        t, count, d = self.t, self.count, self.t.head_dim
        n = max(map(len, sent.values()))
        padded = np.zeros((count, n), dtype=np.int32)
        sees, depth = np.zeros((count, n, n), dtype=bool), np.zeros((count, n), dtype=np.int32)
        size = [len(sent.get(lane, ())) for lane in range(count)]
        pools, flat, valid, start = pools_of([p + m for p, m in zip(position.tolist(), size)], size), [], [], {}
        for a, b, m, _ in pools:
            for lane in range(a, b):
                start[lane] = sum((y - x) * z for x, y, z, _ in pools if y <= a) + (lane - a) * m
        sees[:, :, 0] = True
        for lane, tree in sent.items():
            m = len(tree)
            padded[lane, :m] = len(flat) + np.arange(m)
            valid += range(start[lane], start[lane] + m)
            flat += [node[0] for node in tree]
            depth[lane, :m] = [node[2] for node in tree]
            for c in range(1, m):
                sees[lane, c] = sees[lane, tree[c][1]]
                sees[lane, c, c] = True
        seen = int(position.max()) + n
        self.ensure(seen)
        allowed = np.zeros((count, n, seen), dtype=bool)
        for lane, p in enumerate(position.tolist()):
            allowed[lane, :, :p] = True
            allowed[lane, :, p : p + n] = sees[lane]
        mask = mx.where(mx.array(allowed), 0.0, -1e9).astype(DTYPE)[:, None]
        where = mx.array((position[:, None] + depth).reshape(-1))
        padded, valid = mx.array(padded.reshape(-1)), mx.array(valid)
        index = (mx.array(position)[:, None] + mx.arange(n)[None])[:, None, :, None]
        index = mx.broadcast_to(index, (count, t.kv_heads, n, d))
        x = t.embed(mx.array(flat))
        r = x.shape[0]
        # The linear layers see one long row of the tokens sent; attention needs a grid of lanes by cells.
        block = lambda z: z[padded].reshape(count, n, -1, d).transpose(0, 2, 1, 3)
        turn = lambda z: t.rope(z[padded][:, None], where).reshape(count, n, -1, d).transpose(0, 2, 1, 3)
        for i, layer in enumerate(t.layers):
            a = layer.self_attn
            q, k, v = t.qkv[i](layer.input_layernorm(x))
            q, k = turn(a.q_norm(q.reshape(r, t.heads, d))), turn(a.k_norm(k.reshape(r, t.kv_heads, d)))
            self.k[i] = mx.put_along_axis(self.k[i], index, k, axis=2)
            self.v[i] = mx.put_along_axis(self.v[i], index, block(v.reshape(r, t.kv_heads, d)), axis=2)
            y = [attend(q[a_:b_, :, :m], self.k[i][a_:b_, :, :far], self.v[i][a_:b_, :, :far], mask[a_:b_, :, :m, :far], m > 1)
                 .transpose(0, 2, 1, 3).reshape((b_ - a_) * m, -1) for a_, b_, m, far in pools]
            x = t.feed_forward(i, x + a.o_proj(mx.concatenate(y)[valid]))
            if i + 1 in (4, 14):
                mx.async_eval(x)
        return t.choose(t.lm.norm(x))


class WholeEngine(Engine):
    def __init__(self, target, head, tables, ane=None):
        super().__init__(target, None, ane)
        self.head, self.tables = head, tables
        self.sizes = [(rows, self.measure(rows)) for rows in (16, 32, 48, 64)]

    def measure(self, rows):
        """Milliseconds of a pass that verifies this many rows. Each chip has its own steps, so they are timed once here."""
        store, spent = Lanes(self.t, 1), []
        tree = [(1000 + i, max(0, i - 1), i, 0) for i in range(rows)]
        for _ in range(8):
            begin = time.perf_counter()
            chosen = store.step(np.array([200], dtype=np.int32), {0: tree})
            mx.eval(chosen, store.k, store.v)
            spent.append(1e3 * (time.perf_counter() - begin))
        return sorted(spent[2:])[2]

    def transcribe(self, audios, lanes=12, rows=0, cells=0, group=8):
        """lanes: segments in flight; rows: rows Qwen verifies per pass, 0 to choose them for every pass; cells: at most this
        many of them per segment; group: prompts read together, ahead of the lanes that will need them."""
        t, head = self.t, self.head
        sizes, cells = [(rows, 1.0)] if rows else self.sizes, cells or max(12, min(64, 128 // lanes))
        assert all(len(a) <= 30 * 16000 for a in audios), "segments may be up to 30 seconds"
        limits = [resolve(len(a)) for a in audios]
        written, checks = [None] * len(audios), 0
        begin = time.perf_counter()
        lanes = min(lanes, len(audios))
        store = Lanes(t, lanes)
        reader = DraftReader(t, self.prompts, audios, min(group, lanes), (head.layer,), self.ane)
        reader.draft_head = head
        owner, plans = [None] * lanes, {}
        position = np.zeros(lanes, dtype=np.int32)
        rounds = sent_rows = 0
        cpu, typical = 0.0, 16 * sum(map(len, audios)) / len(audios) / 16000
        free = list(range(lanes))
        while True:
            while free:
                s = None
                if reader.late(bool(plans)):
                    break
                while item := reader.next():
                    i, segment, token = item
                    if token in ENDS:
                        written[i] = []
                        continue
                    s = free.pop(0) if segment["length"] > typical else free.pop()  # long segments in front, see pools_of
                    typical = 0.9 * typical + 0.1 * segment["length"]
                    store.fill(s, segment)
                    written[i], owner[s], position[s] = [token], i, segment["length"]
                    numbers, place, scores, hidden = segment["draft"]
                    plans[s] = Plan(head, self.tables, np.array(numbers), np.array(place), head.column(np.array(scores, copy=False), hidden))
                    break
                if s is None:
                    break
            if not plans:
                break
            if len(plans) < len(owner) and not reader.todo and not reader.waiting:  # drop the empty lanes
                keep = sorted(plans)
                store.take(keep)
                owner, position = [owner[s] for s in keep], position[keep]
                plans = {n: plans[s] for n, s in enumerate(keep)}
            tick = time.perf_counter()
            trees = select(plans, sizes, cells)
            sent = {s: [(written[owner[s]][-1], 0, 0, plans[s].at), *trees[s]] for s in trees}
            cpu += time.perf_counter() - tick
            chosen = store.step(position, sent)
            answer = chosen.tolist()
            rounds, sent_rows = rounds + 1, sent_rows + sum(map(len, sent.values()))
            tick = time.perf_counter()
            first, moves, free = 0, {}, []
            for s, tree in sent.items():
                i = owner[s]
                children = {(node[1], node[0]): (c, node[3]) for c, node in enumerate(tree) if c}
                here, path, at, new = 0, [], plans[s].at, []
                while True:
                    token = answer[first + here]
                    new.append(token)
                    if (here, token) not in children:
                        break
                    here, at = children[here, token]
                    path.append(here)
                first += len(tree)
                checks += 1
                if self.extend(written[i], new, limits[i]):
                    owner[s], position[s] = None, 0
                    del plans[s]
                    free.append(s)
                    continue
                if path != list(range(1, len(path) + 1)):
                    moves[s] = int(position[s]), path
                position[s] += len(new)
                plan = plans[s]
                begin_at, ahead = plan.at, []  # what Qwen chose behind the first wrong token
                for c, (_, parent, _, after) in enumerate(tree[1:], 1):
                    if parent != c - 1 or after != begin_at + c or tree[c][0] != plan.draft[after - 1]:
                        break
                    ahead.append(answer[first - len(tree) + c])
                skip = max(0, at - begin_at)
                plan.settle(at, written[i][1:])
                here = max(begin_at + 1 + skip, plan.at)
                plan.hear(here, ahead[here - begin_at - 1 :])
            free = [s for s, i in enumerate(owner) if i is None]
            store.move(moves)
            cpu += time.perf_counter() - tick
        reader.close()
        return written, dict(seconds=time.perf_counter() - begin, rounds=rounds, rows=sent_rows, checks=checks, cpu=cpu,
                             encoded_on_ane=reader.from_ane)


class DraftReader(Reader):
    """Reads prompts ahead, a group at a time, and drafts their whole text in the same evaluation."""

    def next(self):
        if not self.waiting and self.todo:
            ids, features = self.take()
            segments, first = self.prompts.read(features, self.keep)
            states = [s.pop("kept")[0][: s["audio"]] for s in segments]
            ends = np.cumsum([z.shape[0] for z in states]).tolist()
            spans = list(zip([0, *ends[:-1]], ends))
            made = self.draft_head(mx.concatenate(states), spans)
            mx.eval(first, made, [[v for v in s.values() if not isinstance(v, int)] for s in segments])
            for s, (a, b) in zip(segments, spans):
                s["draft"] = [z[a:b] for z in made]
            self.waiting = [(i, s, token) for i, s, token in zip(ids, segments, first.tolist())]
        return self.waiting.pop(0) if self.waiting else None


def resolve(samples):
    from mlx_qwen3_asr.generate import resolve_max_new_tokens
    return resolve_max_new_tokens(None, audio_duration_sec=samples / 16000)
