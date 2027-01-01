"""Time ordinary batching, slots without a draft, EAGLE-3, EchoDraft and EchoDraft-Full with many segments at a time.

    python bench_large.py test.jsonl --tune tune.jsonl --model Qwen/Qwen3-ASR-1.7B --draft echodraft --eagle3 eagle3 \\
        --full full --calibration ../calibration/1.7b.json --vocab ../vocab/1.7b.json --slots 1 8 16 32 64 --out result.json

Both lists have one {"id", "corpus", "path"} per line; 16 kHz mono files of 0.5 to 30 seconds. Use several times as many
segments as slots. The number of guesses of EAGLE-3 and EchoDraft is the fastest one on the second list. All methods run in
one process, so the card needs room for more than one model (24 GB for 64 slots). They run once in order and once in reverse
order, twice each; one segment at a time runs once. Segments on which Qwen writes up to the limit are left out, because the
whole batch waits for them at the end."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from echodraft_batch.eagle3 import Eagle3
from echodraft_batch.engine import LONGEST, MAX_NEW, Engine
from echodraft_batch.models import EchoDraft, Target
from echodraft_batch.prompts import audio_tokens
from echodraft_batch.whole import WholeEngine, WholeHead

METHODS = ("ordinary", "slots", "eagle3", "echodraft", "full")
START = {1: 7, 2: 7, 4: 7, 8: 6, 16: 5, 32: 4, 64: 3, 128: 2}  # where the search for the number of guesses begins


def load(path):
    rows = [json.loads(line) for line in open(path)]
    audios = []
    for r in rows:
        x, rate = sf.read(Path(path).resolve().parent / r["path"], dtype="float32")
        assert rate == 16000 and x.ndim == 1 and rate // 2 <= len(x) <= 30 * rate, f"{r['path']}: 16 kHz mono, 0.5 to 30 seconds"
        audios.append(np.ascontiguousarray(x))
    return rows, audios


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segments")
    for name in ("tune", "model", "draft", "eagle3", "full", "calibration", "vocab", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--slots", type=int, nargs="+", default=[1, 8, 16, 32, 64])
    p.add_argument("--rows", type=int, nargs="+", default=[32, 64, 96, 128, 192, 256, 384, 512],
                   help="numbers of tokens EchoDraft-Full may verify in one round")
    a = p.parse_args()

    rows, audios = load(a.segments)
    _, tune = load(a.tune)
    target = Target(a.model)
    drafts = dict(eagle3=Eagle3(a.eagle3, target, a.vocab), echodraft=EchoDraft(a.draft, target, a.vocab))
    full, tables = WholeHead(a.full, target), json.loads(Path(a.calibration).read_text())

    def make(method, slots, guesses=0):
        if method == "full":
            return WholeEngine(target, full, tables, ((slots, LONGEST),), rows=tuple(a.rows))
        return Engine(target, drafts.get(method), slots, guesses)

    def release():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def fastest(method, slots):
        """Try a number of guesses and its neighbours until both neighbours are slower."""
        seconds = {}

        def measure(k):
            engine = make(method, slots, k)
            engine.transcribe(tune[:slots])
            seconds[k] = statistics.median(engine.transcribe(tune)[1]["seconds"] for _ in range(1 if slots == 1 else 3))
            del engine
            release()

        k = START.get(slots, 3)
        measure(k)
        while True:
            k = min(seconds, key=seconds.get)
            new = [n for n in (k - 1, k + 1) if 1 <= n <= 9 and n not in seconds]
            if not new:
                return k, seconds
            for n in new:
                measure(n)

    engine = make("slots", 1)
    alone = engine.transcribe(audios, False)[0]  # one segment at a time: what the other texts are compared with
    endless = [i for i, tokens in enumerate(alone) if len(tokens) >= MAX_NEW]
    left_out = [rows[i]["id"] for i in endless]
    rows, audios, alone = ([x for i, x in enumerate(v) if i not in endless] for v in (rows, audios, alone))
    del engine
    release()

    engine = make("slots", max(a.slots))
    prompts = []
    for _ in range(4):  # encoding the audio and reading the prompts, without decoding; the first time is a warm-up
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for shape, ids in engine.prompts.groups([audio_tokens(len(x)) for x in audios]):
            engine.prompts.run(shape, [audios[i] for i in ids])
        torch.cuda.synchronize()
        prompts.append(time.perf_counter() - begin)
    del engine
    release()

    result = dict(model=Path(a.model).name, device=torch.cuda.get_device_name(), torch=torch.__version__, left_out=left_out,
                  seconds_of_audio=sum(map(len, audios)) / 16000, prompts_only=prompts[1:],
                  ids=[[r["corpus"], r["id"]] for r in rows], tune={}, runs=[])
    guesses = {}
    for slots in a.slots:
        for method in drafts:
            guesses[method, slots], seconds = fastest(method, slots)
            result["tune"][f"{method} {slots}"] = seconds
            print(f"{method} {slots}: {guesses[method, slots]} guesses", flush=True)

    order = [(m, s) for s in a.slots for m in METHODS if not (s == 1 and m == "slots")]
    for turn, todo in enumerate((order, [x for x in order[::-1] if x[1] > 1])):
        for method, slots in todo:
            engine = make(method, slots, guesses.get((method, slots), 0))
            how = () if method == "full" else (method != "ordinary",)
            engine.transcribe(audios[: max(24, slots)], *how)  # warm up
            for _ in range(1 if slots == 1 else 2):
                written, stats = engine.transcribe(audios, *how)
                result["runs"].append(dict(
                    turn=turn, method=method, slots=slots, guesses=guesses.get((method, slots)), seconds=stats["seconds"],
                    rounds=stats["rounds"], differ=sum(x != y for x, y in zip(written, alone)),
                    peak_gib=torch.cuda.max_memory_reserved() / 2**30))
                print(f"{method:10s}{slots:4d} {stats['seconds']:7.2f} s", flush=True)
            del engine
            release()
            Path(a.out).write_text(json.dumps(result))

    print(f"\n{len(audios)} segments, {result['seconds_of_audio'] / 60:.0f} minutes; encoder and prompts alone "
          f"{statistics.median(result['prompts_only']):.2f} s\nslots " + "".join(f"{m:>18s}" for m in METHODS))
    for slots in a.slots:
        middle = {m: statistics.median(v) for m in METHODS if (v := [r["seconds"] for r in result["runs"] if (r["method"], r["slots"]) == (m, slots)])}
        print(f"{slots:5d} " + "".join(f"{middle[m]:9.2f} s {middle['ordinary'] / middle[m]:5.2f}x" if m in middle else " " * 18 for m in METHODS))


if __name__ == "__main__":
    main()
