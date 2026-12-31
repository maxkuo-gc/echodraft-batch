"""Decode many segments at once. Every round is one CUDA Graph: Qwen verifies the guesses of all slots, the accepted
tokens are counted, and the draft guesses again. A segment that ends is replaced by the next one."""
import time

import torch

from .models import ENDS
from .prompts import SHAPES, SINGLE, PromptGraphs, audio_tokens

LONGEST = 704  # places per slot: 30 seconds of audio, the prompt and the text
BUCKETS = (160, 256, 384, 512, LONGEST)  # attention looks at this many places; one graph for each
MEMORY = 392  # audio tokens the draft can read per slot
MAX_NEW = 256


class Engine:
    """guesses=0 decodes without the draft. The graphs are recorded here, so create one engine and keep it."""

    def __init__(self, target, draft=None, slots=16, guesses=5):
        self.t, self.draft, self.slots = target, draft if guesses else None, slots
        self.guesses = guesses if draft else 0
        self.prompts = PromptGraphs(target, self.draft, self.guesses, SINGLE if slots == 1 else SHAPES)
        zeros = lambda *shape, dtype=torch.bfloat16: torch.zeros(*shape, dtype=dtype, device="cuda")
        self.cache = zeros(len(target.layers), 2, slots, target.kv_heads, LONGEST, target.dim)
        self.ids, self.position = zeros(slots, self.guesses + 1, dtype=torch.long), zeros(slots, dtype=torch.long)
        if self.draft:
            d = self.draft
            self.keys, self.values = (zeros(slots, d.kv_heads, MEMORY, d.dim) for _ in range(2))
            self.mask = zeros(slots, 1, d.heads // d.kv_heads, MEMORY, dtype=torch.bool)
            self.mask[..., 0] = True  # an empty slot must see something, or its softmax is undefined
        self.host = [torch.zeros(slots, self.guesses + 1, dtype=torch.long).pin_memory(),
                     torch.zeros(slots, dtype=torch.long).pin_memory()]
        self.graphs, pool = {}, None
        with torch.inference_mode():
            for seen in BUCKETS:
                for _ in range(2):  # the first runs compile kernels and allocate, which a graph cannot record
                    self.round(seen)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    outputs = self.round(seen)
                pool = pool or graph.pool()
                self.graphs[seen] = graph, outputs

    def round(self, seen):
        """Verify, accept and guess again. Returns Qwen's choices (slots, guesses + 1) and how many guesses were accepted."""
        keys, values = ([layer[i] for layer in self.cache] for i in (0, 1))
        chosen, last, kept = self.t.verify(self.ids, self.position, keys, values, seen, self.draft.keep if self.draft else ())
        accepted = (self.ids[:, 1:] == chosen[:, :-1]).long().cumprod(1).sum(1)
        token = chosen.gather(1, accepted[:, None])[:, 0]
        self.position.add_(accepted + 1).clamp_(max=LONGEST - self.guesses - 2)
        if self.draft:
            row = torch.arange(self.slots, device="cuda")
            states = torch.stack([last[row, accepted], *(kept[layer][row, accepted] for layer in self.draft.middle)], 1)
            self.ids[:, 1:] = self.draft.guess(states, token, self.position, self.keys, self.values, self.mask, self.guesses)
        self.ids[:, 0] = token
        return chosen, accepted

    def load(self, slot, segment):
        n = segment["length"]
        self.cache[:, :, slot, :, :n], self.position[slot], self.ids[slot, 0] = segment["cache"], n, segment["token"]
        if self.draft:
            n = segment["audio"]
            self.keys[slot, :, :n], self.values[slot, :, :n] = segment["keys"], segment["values"]
            self.mask[slot], self.ids[slot, 1:] = False, segment["guesses"]
            self.mask[slot, :, :, :n] = True

    @torch.inference_mode()
    def transcribe(self, audios, refill=True):
        """audios: a list of 16 kHz mono float32 arrays, up to 30 seconds each. Returns the tokens of each segment and
        statistics. refill=False is ordinary batching: the next segments start when all slots have finished."""
        assert all(400 <= len(a) <= 30 * 16000 for a in audios), "segments may be up to 30 seconds"
        torch.cuda.synchronize()
        begin = time.perf_counter()
        groups = self.prompts.groups([audio_tokens(len(a)) for a in audios])
        waiting, written = [], [None] * len(audios)
        owner, reach = [None] * self.slots, [0] * self.slots  # segment and position of each slot
        rounds = busy = 0

        def read_ahead():
            if groups:
                shape, ids = groups.pop(0)
                waiting.extend(zip(ids, self.prompts.run(shape, [audios[i] for i in ids])))

        def fill(slot):
            while waiting or groups:
                if not waiting:
                    read_ahead()
                index, segment = waiting.pop(0)
                host, done, row = segment["host"]
                done.synchronize()
                token = int(host[row])
                written[index] = [] if token in ENDS else [token]
                if written[index]:
                    owner[slot], reach[slot] = index, segment["length"]
                    return self.load(slot, segment)

        for slot in range(self.slots):
            fill(slot)
        finished = torch.cuda.Event()
        while any(i is not None for i in owner):
            need = max(r for r, i in zip(reach, owner) if i is not None) + self.guesses + 1
            graph, outputs = self.graphs[next(b for b in BUCKETS if b >= need)]
            graph.replay()
            for host, value in zip(self.host, outputs):
                host.copy_(value, non_blocking=True)
            finished.record()
            rounds, busy = rounds + 1, busy + sum(i is not None for i in owner)
            # Queue the next prompts while the GPU works on this round. Ordinary batching needs a whole batch of them.
            if len(waiting) < (max(1, self.slots // 2) if refill else self.slots):
                read_ahead()
            finished.synchronize()
            chosen, accepted = (host.tolist() for host in self.host)
            free = []
            for slot, index in enumerate(owner):
                if index is None:
                    continue
                new = chosen[slot][: accepted[slot] + 1]
                reach[slot] += len(new)
                end = next((i for i, token in enumerate(new) if token in ENDS), None)
                written[index] += new[:end]
                if end is not None or len(written[index]) >= MAX_NEW:
                    del written[index][MAX_NEW:]
                    owner[slot] = None
                    free.append(slot)
            if not refill:
                free = range(self.slots) if all(i is None for i in owner) else []
            for slot in free:
                fill(slot)
        torch.cuda.synchronize()
        return written, dict(seconds=time.perf_counter() - begin, rounds=rounds, slots_in_use=busy / max(rounds, 1))

    def text(self, tokens):
        from qwen_asr.inference.utils import parse_asr_output
        return parse_asr_output(self.t.processor.tokenizer.decode(tokens))[1]
