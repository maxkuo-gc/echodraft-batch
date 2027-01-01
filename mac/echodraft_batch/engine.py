"""Batched decoding with slots: a segment that ends is replaced by the next one, and every round verifies the guesses of
all slots together. The text is what Qwen writes on its own, up to rounding."""
import time

import mlx.core as mx
import numpy as np
from mlx_qwen3_asr.generate import _detect_repetition, resolve_max_new_tokens

from .eagle3 import Eagle3, Eagle3Slots
from .front import PromptReader, encode
from .models import DTYPE, pools_of

ENDS = {151643, 151645}


class Slots:
    """Keys and values of every slot. Each row writes at its own true positions; rejected guesses are overwritten."""

    def __init__(self, target, count, size=384):
        self.size = size
        shape = (count, target.kv_heads, size, target.head_dim)
        self.k = [mx.zeros(shape, dtype=DTYPE) for _ in target.layers]
        self.v = [mx.zeros(shape, dtype=DTYPE) for _ in target.layers]
        mx.eval(self.k, self.v)

    def ensure(self, need):
        if need > self.size:
            add = -(-(need - self.size) // 128) * 128
            grow = lambda a: mx.concatenate([a, mx.zeros((*a.shape[:2], add, a.shape[3]), dtype=a.dtype)], axis=2)
            self.k, self.v, self.size = [grow(a) for a in self.k], [grow(a) for a in self.v], self.size + add

    def fill(self, slot, keys, values):
        n = keys[0].shape[2]
        self.ensure(n)
        for i in range(len(self.k)):
            self.k[i][slot, :, :n] = keys[i][0]
            self.v[i][slot, :, :n] = values[i][0]

    def writer(self, position, n, seen):
        b, kv, _, d = self.k[0].shape
        index = (mx.array(position)[:, None] + mx.arange(n)[None])[:, None, :, None]
        index = mx.broadcast_to(index, (b, kv, n, d))

        def store(i, k, v):
            self.k[i] = mx.put_along_axis(self.k[i], index, k, axis=2)
            self.v[i] = mx.put_along_axis(self.v[i], index, v, axis=2)
            return self.k[i][:, :, :seen], self.v[i][:, :, :seen]

        return store

    def take(self, rows):
        rows = mx.array(rows)
        self.k, self.v = [a[rows] for a in self.k], [a[rows] for a in self.v]


class DraftSlots:
    """What the draft needs per slot: the audio memory and the states where the last token was chosen."""

    def __init__(self, draft, count, width, longest=400):
        shape = (count, draft.kv_heads, longest, draft.head_dim)
        self.draft = draft
        self.k, self.v = mx.zeros(shape, dtype=DTYPE), mx.zeros(shape, dtype=DTYPE)
        self.length = np.zeros(count, dtype=np.int32)
        self.states = mx.zeros((count, 1 + len(draft.middle), width), dtype=DTYPE)

    def pick(self, last, kept, *at):
        d = self.draft
        return mx.stack([last[at], *(kept[d.keep.index(layer)][at] for layer in d.middle)], axis=-2)

    def fill(self, slot, segment, audio_start):
        d, n = self.draft, segment["audio"]
        assert n <= self.k.shape[2], "segments may be up to 30 seconds"
        k, v = d.memory(segment["kept"][d.keep.index(d.memory_layer)][None, :n], audio_start)
        self.k[slot, :, :n], self.v[slot, :, :n], self.length[slot] = k[0], v[0], n
        middle = [segment["kept"][d.keep.index(layer)][-1] for layer in d.middle]
        self.states[slot] = mx.stack([segment["last"], *middle])

    def guess(self, token, position, count):
        seen = int(self.length.max())
        mask = None
        if (self.length != seen).any():
            mask = mx.where(mx.arange(seen)[None] < mx.array(self.length)[:, None], 0.0, -1e9)
            mask = mask.astype(DTYPE)[:, None, None]
        return self.draft.guess(self.states, token, mx.array(position), self.k[:, :, :seen], self.v[:, :, :seen], mask, count)

    def take(self, rows):
        index = mx.array(rows)
        self.k, self.v, self.states, self.length = self.k[index], self.v[index], self.states[index], self.length[rows]


class Reader:
    """Segments that are encoded and read ahead, a group at a time, and wait for a free slot.

    With a Neural Engine encoder the GPU encodes the first group and the Neural Engine works ahead on the rest."""

    def __init__(self, target, prompts, audios, group, keep, ane=None):
        self.t, self.prompts, self.audios, self.group, self.keep = target, prompts, audios, group, keep
        self.todo, self.waiting, self.ane, self.mels, self.head = list(range(len(audios))), [], None, {}, None
        self.from_ane = 0  # segments whose features came from the Neural Engine
        if ane and len(audios) > group:
            self.ane = ane
            self.head = self.encode(self.todo[:group])
            mx.async_eval(self.head)
            self.mels = {i: target.mel(audios[i]) for i in self.todo[group:]}
            ane.submit({i: np.array(m) for i, m in self.mels.items() if m.shape[1] >= 100})

    def encode(self, ids):
        return encode(self.t.encoder, [self.mels[i] if i in self.mels else self.t.mel(self.audios[i]) for i in ids])

    patient = True  # whether to go on decoding when the Neural Engine is not ready, instead of encoding on the GPU

    def late(self, busy):
        """Whether to come back later: the next features are not ready, and there is other work to do."""
        if not (self.patient and busy and self.ane and self.head is None and self.todo and not self.waiting):
            return False
        return sum(map(self.ane.ready, self.todo)) < min(4, self.group, len(self.todo))

    def take(self):
        if self.ane is None:
            ids, self.todo = self.todo[: self.group], self.todo[self.group :]
            return ids, self.encode(ids)
        if self.head is not None:
            ids, self.todo, features, self.head = self.todo[: self.group], self.todo[self.group :], self.head, None
            return ids, features
        ready = [i for i in self.todo if self.ane.ready(i)][: self.group]
        if len(ready) >= min(4, self.group, len(self.todo)):
            self.todo = [i for i in self.todo if i not in ready]
            self.from_ane += len(ready)
            return ready, [mx.array(self.ane.result(i)) for i in ready]
        ids, self.todo = self.todo[-self.group :], self.todo[: -self.group]  # not ready yet: do the furthest ones here
        return ids, self.encode(ids)

    def next(self):
        if not self.waiting and self.todo:
            ids, features = self.take()
            segments, first = self.prompts.read(features, self.keep)
            mx.eval(first, [[v for v in s.values() if not isinstance(v, int)] for s in segments])
            self.waiting = [(i, s, token) for i, s, token in zip(ids, segments, first.tolist())]
        return self.waiting.pop(0) if self.waiting else None

    def close(self):
        if self.ane:
            self.ane.stop()


class Engine:
    def __init__(self, target, draft=None, ane=None):
        self.t, self.draft, self.ane = target, draft, ane
        self.prompts, self.pooled, self.eagle3 = PromptReader(target), True, isinstance(draft, Eagle3)

    def transcribe(self, audios, slots=12, guesses=4, group=8):
        """audios: a list of 16 kHz mono float32 arrays, up to 30 seconds each. guesses=0 decodes without the draft.
        Returns the tokens of each segment and a dict of statistics."""
        t, draft = self.t, self.draft if guesses else None
        assert all(len(a) <= 30 * 16000 for a in audios), "segments may be up to 30 seconds"
        limits = [resolve_max_new_tokens(None, audio_duration_sec=len(a) / 16000) for a in audios]
        written = [None] * len(audios)
        n = (guesses if draft else 0) + 1
        begin = time.perf_counter()
        count = min(slots, len(audios))
        cache = Slots(t, count)
        width, eagle3 = t.embed.weight.shape[1] * 32 // t.embed.bits, self.eagle3 and draft is not None
        self.prompts.draft = draft if eagle3 else None
        ahead = (Eagle3Slots(draft, count, width, cache.size) if eagle3 else DraftSlots(draft, count, width)) if draft else None
        reader = Reader(t, self.prompts, audios, min(group, slots), draft.keep if draft else (), self.ane)
        owner = [None] * count
        position, token = np.zeros(count, dtype=np.int32), np.zeros(count, dtype=np.int32)
        free, rounds, busy = list(range(count)), 0, 0
        typical = 16 * sum(map(len, audios)) / len(audios) / 16000
        while True:
            for slot in free:
                owner[slot] = None
            free = sorted(free)
            while free:
                filled = False
                if reader.late(any(i is not None for i in owner)):
                    break
                while item := reader.next():
                    index, segment, first = item
                    if first in ENDS:
                        written[index] = []
                        continue
                    slot = free.pop(0) if segment["length"] > typical else free.pop()  # long segments in front, see pools_of
                    typical, filled = 0.9 * typical + 0.1 * segment["length"], True
                    cache.fill(slot, segment["keys"], segment["values"])
                    if ahead:
                        ahead.fill(slot, segment, t.audio_start)
                    owner[slot], position[slot], token[slot], written[index] = index, segment["length"], first, [first]
                    break
                if not filled:
                    break
            rows = [s for s, i in enumerate(owner) if i is not None]
            if not rows:
                break
            if len(rows) < len(owner) and not reader.todo and not reader.waiting:  # drop the empty slots
                cache.take(rows)
                if ahead:
                    ahead.take(rows)
                owner, position, token = [owner[s] for s in rows], position[rows], token[rows]
            free = []
            b = len(owner)
            ids = mx.array(token)[:, None]
            if ahead:
                guess = ahead.guess(mx.array(token), position, n - 1)
                mx.async_eval(guess)
                ids = mx.concatenate([ids, guess], axis=1)
            seen = int(position.max()) + n
            cache.ensure(seen)
            reach = mx.array(position)[:, None, None] + mx.arange(n)[None, :, None]
            mask = mx.where(mx.arange(seen)[None, None] <= reach, 0.0, -1e9).astype(DTYPE)[:, None]
            pools = pools_of([int(p) + n for p in position], [n] * b) if self.pooled else None
            last, kept = t.run(t.embed(ids), mx.array(position), cache.writer(position, n, seen), mask,
                               draft.keep if draft else (), by_matmul=n > 1, pools=pools)
            chosen = t.choose(last)
            mx.eval(chosen, ids)
            picked, before = chosen, position.copy()
            chosen, sent = chosen.tolist(), ids.tolist()
            rounds, busy = rounds + 1, busy + len(rows)
            accepted = []
            for s in range(b):
                if owner[s] is None:
                    accepted.append(0)
                    free.append(s)
                    continue
                a = 0
                while a < n - 1 and sent[s][a + 1] == chosen[s][a]:
                    a += 1
                accepted.append(a)
                position[s] += a + 1
                token[s] = chosen[s][a]
                if self.extend(written[owner[s]], chosen[s][: a + 1], limits[owner[s]]):
                    free.append(s)
            if eagle3:
                ahead.read(picked, mx.array(accepted), kept, mx.array(before))
            elif ahead:
                ahead.states = ahead.pick(last, kept, mx.arange(b), mx.array(accepted))
        reader.close()
        return written, dict(seconds=time.perf_counter() - begin, rounds=rounds, slots_in_use=busy / max(rounds, 1),
                             encoded_on_ane=reader.from_ane)

    @staticmethod
    def extend(tokens, new, limit):
        """Append new tokens one by one, as decoding without a draft would. Returns True when the segment has ended."""
        for token in new:
            if token in ENDS:
                return True
            tokens.append(token)
            if len(tokens) >= limit or _detect_repetition(tokens):
                return True
        return False

    def text(self, tokens):
        from mlx_qwen3_asr.tokenizer import parse_asr_output
        return parse_asr_output(self.t.tokenizer.decode(tokens))[1]
