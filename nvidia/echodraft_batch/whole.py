"""EchoDraft-Full for a batch. The draft writes the whole utterance as soon as the prompt is read, with a probability for
every token and for its alternatives. Each round therefore ranks the candidates of all segments together and lets Qwen
verify the R most probable rows, wherever they are; EchoDraft has to guess token by token and gives every segment the same."""
import heapq
import json
import time
from itertools import count as counter
from pathlib import Path

import numba
import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load_file
from threadpoolctl import threadpool_limits

from .kernels import gate, normalize_and_rotate, rms_norm
from .models import ENDS
from .prompts import SHAPES, SINGLE, PromptGraphs, audio_tokens

ZH, EN, TEXT, EOS = 8453, 6364, 151704, 151645
LONGEST, MAX_NEW = 704, 256
OPINION = (0.97, 0.25, 0.55, 0.2)  # (agreement, factor of a draft token Qwen disagrees with, its own choice as a change, as an insertion)


class WholeHead:
    """The output layer of the draft. It takes the place of an EchoDraft in PromptGraphs, which hands it layer 21."""

    keep, memory_layer, middle, kv_heads, heads = (21,), 21, (), 1, 1

    def __init__(self, folder, target):
        folder, self.t = Path(folder), target
        self.c = json.loads((folder / "config.json").read_text())
        w = load_file(str(folder / "model.safetensors"))
        ids = w.pop("vocab_ids").long()
        self.list, self.chinese = ids.numpy(), set(json.loads((folder / "han_ids.json").read_text()))
        self.ids, self.words = ids.cuda(), target.words[ids.cuda()]
        self.w = {k.removesuffix(".weight"): v.cuda().bfloat16() for k, v in w.items()}
        for i in range(self.c["blocks"]):
            b = f"blocks.{i}."
            self.w[b + "qkv"] = torch.cat([self.w.pop(b + n) for n in "qkv"])
            self.w[b + "gate_up"] = torch.cat([self.w.pop(b + n) for n in ("gate", "up")])
        self.host_words = target.words.float().cpu().numpy()  # to score single tokens on the CPU
        make = lambda n, dtype: torch.zeros(1536, n, dtype=dtype, device="cuda")
        self.shared = make(4, torch.float32), make(2, torch.int32), make(target.width, torch.float32)

    def memory(self, states, position):
        """The whole draft, on the packed rows of the group. states (tokens, width); the rows after the audio are masked."""
        c, w, t, eps = self.c, self.w, self.t, self.c["eps"]
        where, start, counts, (segments, longest, tokens) = self.grid
        d, heads, kv = c["head_dim"], c["heads"], c["kv_heads"]
        share, frame = heads // kv, (position - start).clamp(min=0)
        used = (torch.arange(longest, device="cuda")[None] < counts[:, None])[:, None, None].expand(segments, 1, share * longest, longest)

        def to_grid(rows, n):
            grid = torch.zeros(segments * longest + 1, rows.shape[-1], dtype=rows.dtype, device="cuda")
            return grid.index_copy_(0, where, rows)[:-1].view(segments, longest, n, -1).transpose(1, 2)

        x, inside = rms_norm(states, w["inp"], eps), where.clamp(max=segments * longest - 1)
        for i in range(c["blocks"]):
            b = f"blocks.{i}."
            y = F.linear(rms_norm(x, w[b + "n1"], eps), w[b + "qkv"])
            q = normalize_and_rotate(y[:, : heads * d], w[b + "qn"], eps, t.cos, t.sin, frame, d)
            k = normalize_and_rotate(y[:, heads * d : (heads + kv) * d], w[b + "kn"], eps, t.cos, t.sin, frame, d)
            q = to_grid(q.flatten(1), heads).reshape(segments, kv, share * longest, d)
            y = F.scaled_dot_product_attention(q, to_grid(k.flatten(1), kv), to_grid(y[:, (heads + kv) * d :], kv), attn_mask=used)
            x = x + F.linear(y.reshape(segments, heads, longest, d).transpose(1, 2).reshape(segments * longest, -1)[inside], w[b + "o"])
            x = x + F.linear(gate(F.linear(rms_norm(x, w[b + "n2"], eps), w[b + "gate_up"])), w[b + "down"])
        x = rms_norm(x, w["out"], eps)
        blank = (x @ w["blank"]).float() + w["bias"].float()
        parts = [best_two(part @ self.words.T) for part in x.split(256)]
        value, place = (torch.cat([p[i] for p in parts]) for i in (0, 1))
        total = torch.logaddexp(value[:, 2], blank)
        numbers = torch.cat([value[:, :2], blank[:, None], total[:, None]], 1)
        # One graph runs at a time and its result is copied out at once, so all shapes share these.
        self.made = tuple(shared[: len(x)].copy_(z) for shared, z in zip(self.shared, (numbers, place, x)))
        return states[:, None, :1], states[:, None, :1]

    def guess(self, *_):
        return self.made


class WholePrompts(PromptGraphs):
    def body(self, x, shape):
        self.draft.grid = x["row_to_grid"], self.start, x["counts"], shape
        return super().body(x, shape)

    def run(self, shape, audios):
        graph, inputs, (first, _, _, head) = self.graphs[shape]
        counts = [audio_tokens(len(a)) for a in audios]
        features = self.convolutions(audios)
        inputs["features"][: len(features)] = features
        index = self.index(counts, shape)
        packed = torch.cat(list(index.values())).pin_memory().cuda(non_blocking=True)
        for name, values in zip(index, packed.split([len(v) for v in index.values()])):
            inputs[name].copy_(values)
        graph.replay()
        # A buffer is free again when every segment of its group has been taken over by a slot.
        ring = self.__dict__.setdefault("spare", {}).setdefault(shape, [])
        buffer = next((b for b in ring if not b["left"]), None)
        if buffer is None:
            buffer = dict(left=0, host=[torch.empty_like(x, device="cpu").pin_memory() for x in (first, *head)])
            ring.append(buffer)
        host, buffer["left"] = buffer["host"], len(audios)
        for a, b in zip(host, (first, *head)):
            a.copy_(b, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        out, row = [], 0
        for i, c in enumerate(counts):
            length = self.start + c + self.tail
            out.append(dict(cache=inputs["cache"][:, :, i, :, :length].clone(), length=length, host=(host, done, i, slice(row, row + c)), buffer=buffer))
            row += c + self.tail
        return out


@triton.jit
def _best_two(x_ptr, value_ptr, place_ptr, stride, width, BLOCK: tl.constexpr):
    """Two largest entries of a row, where they are, and the log of the sum of exponentials."""
    row = tl.program_id(0)
    here = tl.arange(0, BLOCK)
    best, second, total = -1.0e9, -1.0e9, 0.0
    at, next_at = 0, 0
    for a in range(0, width, BLOCK):
        x = tl.load(x_ptr + row * stride + a + here, mask=a + here < width, other=-1.0e9).to(tl.float32)
        m = tl.max(x, 0)
        i = tl.argmax(x, 0)
        y = tl.where(here == i, -1.0e9, x)
        n = tl.max(y, 0)
        j = tl.argmax(y, 0)
        top = tl.maximum(best, m)
        total = total * tl.exp(best - top) + tl.sum(tl.exp(x - top), 0)
        # merge (best, second) with (m, n)
        other, other_at = tl.where(m > best, best, m), tl.where(m > best, at, a + i)
        low, low_at = tl.where(m > best, n, second), tl.where(m > best, a + j, next_at)
        second, next_at = tl.where(other >= low, other, low), tl.where(other >= low, other_at, low_at)
        at, best = tl.where(m > best, a + i, at), top
    tl.store(value_ptr + row * 3, best)
    tl.store(value_ptr + row * 3 + 1, second)
    tl.store(value_ptr + row * 3 + 2, best + tl.log(total))
    tl.store(place_ptr + row * 2, at)
    tl.store(place_ptr + row * 2 + 1, next_at)


def best_two(x):
    """x (rows, width), bfloat16. Returns (rows, 3): largest, second, logsumexp; and (rows, 2): where the first two are."""
    value = torch.empty(len(x), 3, dtype=torch.float32, device=x.device)
    place = torch.empty(len(x), 2, dtype=torch.int32, device=x.device)
    _best_two[(len(x),)](x, value, place, x.stride(0), x.shape[1], BLOCK=1024)
    return value, place


@numba.njit(cache=True)
def advance(blank, columns, same, state):
    """CTC forward pass over the draft's scores for a few confirmed tokens. columns (frames, tokens); same[i]: token i
    equals the one before it; state (3, frames): totals of the blank, stay, label. Returns the frame where the last starts."""
    frames = len(blank)
    where = -1
    for n in range(columns.shape[1]):
        first = same[n] == 2
        label = stay = -np.inf
        old_label = old_stay = -np.inf
        top, where = -np.inf, -1
        for f in range(frames):
            before = (0.0 if first else -np.inf) if f == 0 else old_stay
            if same[n] == 0 and f:
                before = np.logaddexp(before, old_label)
            enter = before + columns[f, n]
            old_label, old_stay = state[1, f], state[0, f]
            stay = np.logaddexp(stay, label) + blank[f]  # the label ended in the frame before, or the blank goes on
            label = np.logaddexp(label + columns[f, n], enter)
            state[1, f], state[0, f] = label, stay
            if enter > top:
                top, where = enter, f
    return where


class Clock:
    """The frame where the last confirmed token starts."""

    def __init__(self, blank):
        self.blank, self.last, self.n = blank, None, 0
        self.state = np.stack([np.cumsum(blank), np.full(len(blank), -np.inf)])

    def push(self, tokens, columns):
        before = [self.last, *tokens[:-1]]
        same = np.array([2 if b is None else int(a == b) for a, b in zip(tokens, before)], dtype=np.int64)
        self.last, self.n = tokens[-1], self.n + len(tokens)
        return advance(self.blank, columns, same, self.state)


class Plan:
    """The draft of one segment, the probability of every token and edit, and where to continue."""

    def __init__(self, head, tables, numbers, place, hidden):
        value, blank, total = numbers[:, :2], numbers[:, 2].astype(np.float64), numbers[:, 3]
        self.head, self.hidden, self.peak = head, hidden, np.maximum(blank, value[:, 0])
        chance, empty = np.exp(value - total[:, None]), np.exp(blank - total)
        ids = head.list[place]
        top = np.where(blank >= value[:, 0], -1, ids[:, 0])
        change = np.flatnonzero(np.concatenate([[True], top[1:] != top[:-1]]))
        ends = np.concatenate([change[1:], [len(top)]])
        words = top[change] >= 0
        starts, ends = change[words], ends[words]
        text = top[starts].tolist()
        d = self.draft = [EN if head.chinese.isdisjoint(text) else ZH, TEXT, *text, EOS]
        n, frames = len(starts), len(top)
        after = np.concatenate([starts, [frames]])  # the blank frames before token j are before[j]:after[j]
        before = np.concatenate([[0], ends])
        c0, c1, c2 = chance[:, 0].tolist(), chance[:, 1].tolist(), empty.tolist()
        best = lambda row, a, b: max(range(a, b), key=row.__getitem__)
        lost = [best(c0, a, b) if a < b else -1 for a, b in zip(before.tolist(), after.tolist())]
        other = [best(c1, a, b) for a, b in zip(starts.tolist(), ends.tolist())]
        gap = np.array([c0[j] if j >= 0 else 0.0 for j in lost])
        sure = np.array([0.97] * (n + 1))
        sure[:n] = np.maximum.reduceat(chance[:, 0], change)[words] if n else 0.0
        f = lambda name, x: np.interp(x, *tables[name]).tolist()
        lead = np.concatenate([[0.995, 0.995], sure * (1 - gap)])
        self.main, self.fresh = f("main", lead), f("first", lead)
        p_ins, p_alt = f("ins", gap), f("alt", np.array([c1[j] for j in other]))
        p_del = f("del", np.array([min(c2[a:b]) for a, b in zip(starts.tolist(), ends.tolist())]))
        self.edits = [[], []]
        for j in range(n + 1):
            edits = [(p_ins[j], int(ids[lost[j], 0]), 0)] if lost[j] >= 0 and p_ins[j] > 0.02 and ids[lost[j], 0] != d[j + 2] else []
            if j < n:
                edits += [(p_alt[j], int(ids[other[j], 1]), 1)] if p_alt[j] > 0.02 else []
                edits += [(p_del[j], d[j + 3], 2)] if p_del[j] > 0.02 else []
            self.edits.append(edits)
        self.starts, self.clock, self.at, self.resumed, self.opinion = starts, Clock(blank - self.peak), 0, False, OPINION

    def next(self, at, chance, edited, resumed=False):
        if at < len(self.draft):
            yield chance * (self.fresh if resumed else self.main)[at], self.draft[at], at + 1, edited
            if not edited:
                for p, token, step in self.edits[at]:
                    yield chance * p, token, at + step, 1

    def hear(self, start, opinions):
        """What Qwen chose after draft tokens that come behind an error: opinions[i] is its choice for draft position
        start + i. The text before them had a mistake, but Qwen hears the audio too, so they are worth more than the draft."""
        if self.opinion is None:
            return
        agree, other, change, insert = self.opinion
        d = self.draft
        for j, token in enumerate(opinions, start):
            if j >= len(d):
                break
            if token == d[j]:
                self.main[j] = max(self.main[j], agree)
                continue
            self.main[j] *= other
            known = [e for e in self.edits[j] if e[1] != token]
            step = 2 if j + 1 < len(d) and token == d[j + 1] else 1
            self.edits[j] = [(change, token, step), *([(insert, token, 0)] if step == 1 else []), *known]

    def settle(self, at, done):
        """at: the draft position after the accepted path; done: confirmed tokens after the first; the last is Qwen's own."""
        if at < len(self.draft) and self.draft[at] == done[-1]:
            self.at, self.resumed = at + 1, False
            return
        self.resumed = True
        if len(done) < 3:
            self.at = len(done)
            return
        tokens = done[2 + self.clock.n :]
        frame = self.clock.push(tokens, (self.hidden @ self.head.host_words[tokens].T).astype(np.float64) - self.peak[:, None])
        self.at = len(self.draft) if frame < 0 else 2 + int(np.searchsorted(self.starts, frame, "right"))


def select(live, sizes, cells):
    """live: {slot: Plan}; sizes: [(rows, milliseconds of a pass with that many rows)], ascending. All candidates of all slots
    are ranked by the probability that Qwen reaches them, and the pass gets the number of rows with the most expected
    tokens per millisecond. Returns {slot: [(token, parent cell, depth, draft position after it)]}; cell 0 is the last
    confirmed token. The main path comes first, so that it usually needs no move."""
    heap, tie, trees, count = [], counter(), {s: [] for s in live}, len(live)
    for s, plan in live.items():
        for p, token, at, edited in plan.next(plan.at, 1.0, 0, plan.resumed):
            heap.append((-p, next(tie), s, -1, 0, token, at, edited))
    heapq.heapify(heap)
    seen, taken, gain, best, keep = set(), 0, float(count), 0.0, 0
    sizes = [z for z in sizes if z[0] >= count] or [sizes[-1]]
    for rows, cost in sizes:
        while heap and taken < rows - count:
            p, _, s, parent, depth, token, at, edited = heapq.heappop(heap)
            tree = trees[s]
            if len(tree) >= cells - 1 or (s, parent, token) in seen:
                continue
            seen.add((s, parent, token))
            taken, gain, me = taken + 1, gain - p, len(tree)
            tree.append((token, parent, depth + 1, at, edited, taken))
            for q, following, then, changed in live[s].next(at, -p, edited):
                heapq.heappush(heap, (-q, next(tie), s, me, depth + 1, following, then, changed))
        if gain / cost > best:
            best, keep = gain / cost, taken
        if not heap:
            break
    out = {}
    for s, tree in trees.items():
        # Stable order: unedited first, and parents before children
        order = sorted((i for i in range(len(tree)) if tree[i][5] <= keep), key=lambda i: tree[i][4])
        cell = {-1: 0, **{i: n + 1 for n, i in enumerate(order)}}
        out[s] = [(tree[i][0], cell[tree[i][1]], tree[i][2], tree[i][3]) for i in order]
    return out, next((rows for rows, _ in sizes if rows >= count + keep), sizes[-1][0])


class WholeEngine:
    """lanes: ((how many, places), ...), the segments in flight and how long each may be; most recordings are short, and
    lanes of 704 places for all of them would not fit the memory. rows: the numbers of rows a round may verify; the best one
    is chosen for every round. cells: at most this many of them per segment."""

    def __init__(self, target, head, tables, lanes=((16, LONGEST),), rows=(32, 64, 96, 128), cells=0):
        slots = sum(n for n, _ in lanes)
        cells = cells or max(12, min(32, 128 // slots))
        self.choices = tuple(r for r in ((rows,) if isinstance(rows, int) else rows) if 2 * slots <= r <= slots * cells) or (max(rows),)
        rows = max(self.choices)
        self.t, self.head, self.tables, self.lanes, self.rows, self.cells = target, head, tables, lanes, rows, cells
        assert lanes[0][1] == LONGEST and all(a[1] >= b[1] for a, b in zip(lanes, lanes[1:]))
        self.slots = sum(n for n, _ in lanes)
        self.size = [places for n, places in lanes for _ in range(n)]
        starts = [sum(n for n, _ in lanes[:i]) for i in range(len(lanes))]
        self.where = [(i, s - starts[i]) for i, (n, _) in enumerate(lanes) for s in range(starts[i], starts[i] + n)]
        self.spans = [slice(a, a + n) for a, (n, _) in zip(starts, lanes)]
        self.prompts = WholePrompts(target, head, 1, SINGLE if self.slots == 1 else SHAPES)
        zeros = lambda *shape, dtype=torch.long: torch.zeros(*shape, dtype=dtype, device="cuda")
        self.cache = [zeros(len(target.layers), 2, n, target.kv_heads, places, target.dim, dtype=torch.bfloat16) for n, places in lanes]
        self.sizes = dict(ids=(rows,), position=(rows,), cell=(rows,), base=(self.slots,), sees=(self.slots, cells, cells))
        self.inputs = {k: zeros(*s) for k, s in self.sizes.items()}
        self.moves = zeros(self.slots, cells), zeros(self.slots, cells)
        self.host = torch.zeros(rows, dtype=torch.long).pin_memory()
        self.buckets = tuple(b for b in (160, 256, 384, 512, LONGEST) if b >= min(256, lanes[-1][1]))
        self.graphs, pool = {}, None
        with torch.inference_mode():
            for key in (*((r, seen) for r in self.choices for seen in self.buckets), "move"):
                body = self.move if key == "move" else lambda: self.verify(*key)
                for _ in range(2):
                    body()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    out = body()
                pool = pool or graph.pool()
                self.graphs[key] = graph, out
            # Milliseconds of a round with each number of rows. Every card has its own steps, so they are timed once here.
            self.steps = [(r, self.measure(self.graphs[r, self.buckets[1]][0])) for r in self.choices]

    @staticmethod
    def measure(graph):
        spent = []
        for _ in range(8):
            torch.cuda.synchronize()
            begin = time.perf_counter()
            graph.replay()
            torch.cuda.synchronize()
            spent.append(1e3 * (time.perf_counter() - begin))
        return sorted(spent[2:])[2]

    def move(self):
        """Put the keys and values of an accepted path behind the confirmed tokens."""
        for cache, span in zip(self.cache, self.spans):
            source, target = (z[span][None, None, :, None, :, None].expand(*cache.shape[:4], self.cells, cache.shape[5]) for z in self.moves)
            cache.scatter_(4, target, cache.gather(4, source))

    def verify(self, rows, seen):
        """rows: how many of the inputs are used. seen: attention of the longest lanes looks at this many places, that of the others at all of theirs."""
        t, x, cells = self.t, self.inputs, self.cells
        share, total = t.heads // t.kv_heads, self.slots * cells
        views = []
        for i, ((n, places), span, cache) in enumerate(zip(self.lanes, self.spans, self.cache)):
            here = min(seen, places) if i == 0 else places
            base = x["base"][span]
            place = base[:, None] + torch.arange(cells, device="cuda")
            mask = (torch.arange(places, device="cuda")[None] < base[:, None])[:, None].repeat(1, cells, 1)
            mask = mask.scatter_(2, place[:, None].expand(n, cells, cells), x["sees"][span] > 0)[:, None, :, :here].repeat(1, 1, share, 1)
            views.append((n, here, place[:, None, :, None].expand(n, t.kv_heads, cells, t.dim), mask, cache, slice(span.start * cells, span.stop * cells)))

        cell, position = x["cell"][:rows], x["position"][:rows]

        def to_grid(z):
            return torch.zeros(total + 1, z.shape[-1], dtype=z.dtype, device="cuda").index_copy_(0, cell, z)

        h, inside = F.embedding(x["ids"][:rows], t.words), cell.clamp(max=total - 1)
        for i in range(len(t.layers)):
            q, k, v = (to_grid(z.flatten(1)) for z in t.queries_keys_values(i, h, position))
            out = []
            for n, here, index, mask, cache, part in views:
                part_of = lambda z, heads: z[part].view(n, cells, heads, t.dim).transpose(1, 2)
                keys, values = cache[i, 0], cache[i, 1]
                keys.scatter_(2, index, part_of(k, t.kv_heads))
                values.scatter_(2, index, part_of(v, t.kv_heads))
                y = F.scaled_dot_product_attention(part_of(q, t.heads).reshape(n, t.kv_heads, share * cells, t.dim),
                                                   keys[:, :, :here], values[:, :, :here], attn_mask=mask)
                out.append(y.reshape(n, t.heads, cells, t.dim).transpose(1, 2).reshape(n * cells, -1))
            h = t.finish_layer(i, h, torch.cat(out)[inside])
        return t.choose(t.norm(t.lm.norm, h))

    def transcribe(self, audios):
        with threadpool_limits(1, "blas"), torch.inference_mode():  # products here are small; more threads slow down the rest
            return self._transcribe(audios)

    def _transcribe(self, audios):
        assert all(400 <= len(a) <= 30 * 16000 for a in audios), "segments may be up to 30 seconds"
        slots, cells = self.slots, self.cells
        torch.cuda.synchronize()
        begin = time.perf_counter()
        groups = self.prompts.groups([audio_tokens(len(a)) for a in audios])
        waiting, written, owner = [], [None] * len(audios), [None] * slots
        plans, reach = {}, np.zeros(slots, dtype=np.int64)
        rounds = used = checks = 0
        cpu = wait = 0.0
        moves = {}

        def read_ahead():
            if groups:
                shape, ids = groups.pop(0)
                waiting.extend(zip(ids, self.prompts.run(shape, [audios[i] for i in ids])))

        def fill(free):
            """Give the free lanes to waiting segments, longest first. A segment takes the shortest lane that is long enough."""
            while free:
                if not waiting and not groups:
                    return
                if not waiting:
                    read_ahead()
                for n, (index, segment) in enumerate(waiting):
                    if "plan" not in segment:
                        (first, numbers, place, hidden), done, row, part = segment["host"]
                        done.synchronize()
                        token = int(first[row])
                        written[index] = [] if token in ENDS else [token]
                        if not written[index]:
                            segment["buffer"]["left"] -= 1
                            waiting.pop(n)
                            break
                        segment["plan"] = Plan(self.head, self.tables, *(z[part].numpy().copy() for z in (numbers, place, hidden)))
                        segment["buffer"]["left"] -= 1
                    need = segment["length"] + max(16, len(segment["plan"].draft) * 5 // 4) + cells
                    fits = [s for s in free if self.size[s] >= min(need, LONGEST)]
                    if fits:
                        s = min(fits, key=lambda s: (self.size[s], s))
                        lane, row = self.where[s]
                        self.cache[lane][:, :, row, :, : segment["length"]] = segment["cache"]
                        owner[s], reach[s], plans[s] = index, segment["length"], segment["plan"]
                        free.remove(s)
                        waiting.pop(n)
                        break
                else:  # everything that waits is too long for the free lanes
                    if not groups or len(waiting) > slots:
                        return
                    read_ahead()

        fill(list(range(slots)))
        host = {k: torch.zeros(*s, dtype=torch.long).pin_memory() for k, s in self.sizes.items()}
        arrays = {k: v.numpy() for k, v in host.items()}
        finished = torch.cuda.Event()
        while plans:
            tick = time.perf_counter()
            trees, size = select(plans, self.steps, cells)
            arrays["cell"][:], arrays["position"][:], arrays["sees"][:], n = slots * cells, 0, 0, 0
            arrays["base"][:] = reach
            where = {}
            for s, tree in trees.items():
                where[s] = n
                sees = arrays["sees"][s]
                sees[0, 0] = 1
                arrays["ids"][n], arrays["position"][n], arrays["cell"][n] = written[owner[s]][-1], reach[s], s * cells
                for c, (token, parent, depth, _) in enumerate(tree, 1):
                    sees[c] = sees[parent]
                    sees[c, c] = 1
                    arrays["ids"][n + c], arrays["position"][n + c], arrays["cell"][n + c] = token, reach[s] + depth, s * cells + c
                n += len(tree) + 1
            empty = np.array([s not in trees for s in range(slots)])
            arrays["sees"][empty, :, 0] = 1  # attention over nothing is undefined
            arrays["sees"][:, :, 0] = 1
            used += n
            if moves:
                source = np.tile(np.arange(cells), (slots, 1))
                target = source.copy()
                for s, (base, path) in moves.items():
                    source[s] = target[s] = base + np.arange(cells)
                    source[s, 1 : len(path) + 1] = base + np.array(path)
                self.moves[0].copy_(torch.from_numpy(source))
                self.moves[1].copy_(torch.from_numpy(target))
                self.graphs["move"][0].replay()
                moves.clear()
            for k, v in host.items():
                self.inputs[k].copy_(v, non_blocking=True)
            need = max([int(reach[s]) for s in trees if self.where[s][0] == 0], default=0) + cells
            graph, chosen = self.graphs[size, next(b for b in self.buckets if b >= min(need, LONGEST))]
            graph.replay()
            self.host[:size].copy_(chosen, non_blocking=True)
            finished.record()
            rounds += 1
            cpu += time.perf_counter() - tick
            if len(waiting) < max(1, slots // 2):
                read_ahead()
            tick = time.perf_counter()
            finished.synchronize()
            wait += time.perf_counter() - tick
            tick = time.perf_counter()
            answer, free = self.host.tolist(), []  # free: lanes that ended in this round
            for s, tree in trees.items():
                index, first, plan = owner[s], where[s], plans[s]
                children = {}
                for c, (token, parent, _, at) in enumerate(tree, 1):
                    children[parent, token] = c, at
                here, path, at, new = 0, [], plan.at, []
                while True:
                    token = answer[first + here]
                    new.append(token)
                    if (here, token) not in children:
                        break
                    here, at = children[here, token]
                    path.append(here)
                checks += 1
                if path != list(range(1, len(path) + 1)):
                    moves[s] = int(reach[s]), path
                reach[s] += len(new)
                end = next((i for i, token in enumerate(new) if token in ENDS), None)
                written[index] += new[:end]
                if end is not None or len(written[index]) >= MAX_NEW or reach[s] + cells > LONGEST:  # finished
                    del written[index][MAX_NEW:]
                    owner[s], reach[s] = None, 0
                    del plans[s]
                    moves.pop(s, None)
                    free.append(s)
                    continue
                if plan.opinion:  # the unedited rows behind the first wrong token
                    begin_at, ahead = plan.at, []
                    for c, (token, parent, _, after) in enumerate(tree, 1):
                        if parent != c - 1 or after != begin_at + c or token != plan.draft[after - 1]:
                            break
                        ahead.append(answer[first + c])
                    skip = max(0, at - begin_at)
                    plan.settle(at, written[index][1:])
                    from_here = max(begin_at + 1 + skip, plan.at)
                    plan.hear(from_here, ahead[from_here - begin_at - 1 :])
                else:
                    plan.settle(at, written[index][1:])
                if reach[s] + cells > self.size[s]:  # more text than expected: wait for a longer lane
                    lane, row = self.where[s]
                    if s in moves:
                        base, way = moves.pop(s)
                        block = self.cache[lane][:, :, row]
                        block[:, :, :, base + 1 : base + 1 + len(way)] = block[:, :, :, [base + c for c in way]].clone()
                    length = int(reach[s])
                    waiting.insert(0, (index, dict(cache=self.cache[lane][:, :, row, :, :length].clone(), length=length, plan=plan)))
                    owner[s], reach[s] = None, 0
                    del plans[s]
                    free.append(s)
            fill([s for s in range(slots) if owner[s] is None])
            cpu += time.perf_counter() - tick
        torch.cuda.synchronize()
        return written, dict(seconds=time.perf_counter() - begin, rounds=rounds, rows=used, checks=checks, cpu=cpu, wait=wait)
