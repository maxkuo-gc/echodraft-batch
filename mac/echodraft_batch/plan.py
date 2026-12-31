"""The draft of a segment with the probability of every token and edit, and the choice of the rows that Qwen verifies."""
import heapq
from itertools import count as counter

import numpy as np

ZH, EN, TEXT, EOS = 8453, 6364, 151704, 151645
OPINION = (0.97, 0.25, 0.55, 0.2)  # agreement, factor of a draft token Qwen disagrees with, its choice as a change, as an insertion


class Clock:
    """The frame where the last confirmed token starts (CTC forward pass over the draft's scores, one token at a time)."""

    def __init__(self, blank):
        self.total = np.cumsum(blank)
        self.stay, self.label, self.last, self.enter, self.n = self.total, None, None, None, 0

    def push(self, token, p):
        a = np.concatenate([[0.0 if self.label is None else -np.inf], self.stay[:-1]])
        if self.label is not None and token != self.last:
            a = np.logaddexp(a, np.concatenate([[-np.inf], self.label[:-1]]))
        self.enter = e = p + a
        t = np.cumsum(p)
        self.label = t + np.logaddexp.accumulate(e - t)
        self.stay = self.total + np.concatenate([[-np.inf], np.logaddexp.accumulate(self.label - self.total)[:-1]])
        self.last, self.n = token, self.n + 1

    def frame(self):
        return int(np.argmax(self.enter)) if np.isfinite(self.enter).any() else -1


class Plan:
    """The draft of one segment, the probability of every token and edit, and where to continue."""

    def __init__(self, head, tables, numbers, place, column):
        value, blank, total = numbers[:, :2], numbers[:, 2].astype(np.float64), numbers[:, 3]
        self.column, self.peak = column, np.maximum(blank, value[:, 0]).astype(np.float64)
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
        self.starts, self.clock, self.at, self.resumed = starts, Clock(blank - self.peak), 0, False
        self.opinion = OPINION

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
        for token in tokens:
            self.clock.push(token, self.column(token) - self.peak)
        frame = self.clock.frame()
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
    return out
