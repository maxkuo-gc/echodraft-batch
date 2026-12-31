"""The baseline: ordinary batching. Segments are sorted by length and grouped; each group is encoded, padded on the left,
decoded together without a draft, and finished before the next group starts. Rows that end are dropped."""
import time

import mlx.core as mx
import numpy as np
from mlx_qwen3_asr.generate import _detect_repetition, resolve_max_new_tokens

from .models import DTYPE

ENDS = (151643, 151645)


def plan(audios, max_segments, max_seconds=float("inf")):
    seconds = [len(a) / 16000 for a in audios]
    groups, group, total = [], [], 0.0
    for i in sorted(range(len(audios)), key=lambda i: (seconds[i], i)):
        if group and (len(group) >= max_segments or total + seconds[i] > max_seconds + 1e-6):
            groups.append(group)
            group, total = [], 0.0
        group.append(i)
        total += seconds[i]
    return groups + ([group] if group else [])


class Cache:
    """The interface mlx-qwen3-asr's own decoder layers write to."""

    def __init__(self, target, rows, size):
        shape = (rows, target.kv_heads, size, target.head_dim)
        self.k = [mx.zeros(shape, dtype=DTYPE) for _ in target.layers]
        self.v = [mx.zeros(shape, dtype=DTYPE) for _ in target.layers]
        self.offset = 0

    def update(self, key, value, layer_idx):
        a, b = self.offset, self.offset + key.shape[2]
        self.k[layer_idx][..., a:b, :] = key
        self.v[layer_idx][..., a:b, :] = value
        if layer_idx == len(self.k) - 1:
            self.offset = b
        return self.k[layer_idx][:, :, :b], self.v[layer_idx][:, :, :b]

    def take(self, rows):
        rows = mx.array(rows)
        self.k, self.v = [k[rows] for k in self.k], [v[rows] for v in self.v]


def decode_group(t, audios):
    model = t.model
    embeds, limits = [], []
    for audio in audios:
        mel = t.mel(audio)
        features, _ = t.encoder(mel[None], mx.array([mel.shape[1]]))
        ids = mx.array([t.tokenizer.build_prompt_tokens(features.shape[1])])
        embeds.append(model._inject_audio_features(t.embed(ids), features, ids == model.audio_token_id)[0])
        limits.append(resolve_max_new_tokens(None, audio_duration_sec=len(audio) / 16000))
    lengths = [e.shape[0] for e in embeds]
    longest, room = max(lengths), max(lengths) + max(limits)
    x = mx.stack([mx.pad(e, [(longest - e.shape[0], 0), (0, 0)]) for e in embeds])
    valid = np.zeros((len(audios), room), dtype=bool)
    position = np.zeros((len(audios), longest), dtype=np.int32)
    for i, n in enumerate(lengths):
        valid[i, longest - n :] = True
        position[i, longest - n :] = np.arange(n)
    allowed = np.tril(np.ones((longest, longest), dtype=bool))[None] & valid[:, None, :longest]
    for i, n in enumerate(lengths):  # a padded query must see something, or its softmax is undefined
        pad = np.arange(longest - n)
        allowed[i, pad, pad] = True
    additive = lambda m: mx.where(mx.array(m), 0.0, -1e9).astype(DTYPE)
    cache = Cache(t, len(audios), room)
    three = lambda p: mx.stack([p, p, p], axis=1)
    hidden = model.model(inputs_embeds=x, position_ids=three(mx.array(position)), attention_mask=additive(allowed[:, None]),
                         cache=cache)
    token = mx.argmax(model.lm_head(hidden[:, -1:])[:, -1], axis=-1).tolist()
    masks = additive(valid[:, None, None])
    written = [[] for _ in audios]
    active = list(range(len(audios)))
    while True:
        rows = []
        for row, i in enumerate(active):
            if token[row] in ENDS:
                continue
            written[i].append(token[row])
            if len(written[i]) < limits[i] and not _detect_repetition(written[i]):
                rows.append(row)
        if not rows:
            return written
        if len(rows) < len(active):
            active, token = [active[r] for r in rows], [token[r] for r in rows]
            cache.take(rows)
            masks = masks[mx.array(rows)]
        ids = mx.array(token)[:, None]
        at = mx.array([[lengths[i] + len(written[i]) - 1] for i in active])
        hidden = model.model(inputs_embeds=t.embed(ids), position_ids=three(at),
                             attention_mask=masks[..., : cache.offset + 1], cache=cache)
        token = mx.argmax(model.lm_head(hidden)[:, -1], axis=-1).tolist()


def transcribe(target, audios, max_segments=8, max_seconds=float("inf")):
    written = [None] * len(audios)
    begin = time.perf_counter()
    for group in plan(audios, max_segments, max_seconds):
        for i, tokens in zip(group, decode_group(target, [audios[i] for i in group])):
            written[i] = tokens
    return written, dict(seconds=time.perf_counter() - begin)
