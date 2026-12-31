"""Time ordinary batching, EchoDraft and EchoDraft-Full on the same segments.

    python bench.py segments.jsonl --model qwen-mlx --draft echodraft --vocab ../vocab/1.7b.json --ane encoder.mlpackage \\
        --ane-python ane-venv/bin/python --batch 1 2 4 8 12 --reps 3 --out result.json

segments.jsonl: one {"id", "corpus", "path"} per line; 16 kHz mono files of 0.5 to 30 seconds. In every repetition the two
sides of one batch size run back to back in random order, and each run starts after a rest, because a laptop without a fan
slows down when it is warm. A speedup is the median over repetitions of the ratio of the paired times."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import mlx.core as mx
import soundfile as sf

from echodraft_batch import static_batch
from echodraft_batch.ane_encoder import NeuralEngineEncoder
from echodraft_batch.whole import WholeEngine, WholeHead
from echodraft_batch.engine import Engine
from echodraft_batch.models import EchoDraft, Target

ROWS = 64  # on an M5, verifying up to 64 tokens in one round costs about the same; other chips may differ


def guesses_for(slots):
    return min(7, ROWS // slots - 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("segments")
    p.add_argument("--model", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--vocab")
    p.add_argument("--full", required=True, help="folder of the EchoDraft-Full head")
    p.add_argument("--tables", required=True, help="json with the calibration of its probabilities")
    p.add_argument("--guesses", nargs="+", required=True, help="slots x guesses of EchoDraft, one per batch size, for example 1x7 12x4")
    p.add_argument("--min-rest", type=float, default=20)
    p.add_argument("--ane")
    p.add_argument("--ane-python")
    p.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    p.add_argument("--by-seconds", action="store_true", help="also group by total length: up to 32 segments and 243 seconds")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--rest", type=float, default=1.5, help="rest before each run, as a multiple of the previous run")
    p.add_argument("--corpora", nargs="+")
    p.add_argument("--skip", type=int, default=0, help="leave out the first N segments of every corpus")
    p.add_argument("--take", type=int, default=10**9, help="use at most N segments of every corpus")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert max(a.batch) <= 32, "at most 32 slots"
    assert not a.ane or a.ane_python, "--ane also needs --ane-python, an interpreter with coremltools"

    root, groups = Path(a.segments).parent, {}
    for line in open(a.segments):
        r = json.loads(line)
        if not a.corpora or r["corpus"] in a.corpora:
            groups.setdefault(r["corpus"], []).append(r)
    chosen = [r for rows in groups.values() for r in rows[a.skip : a.skip + a.take]]
    random.Random(0).shuffle(chosen)
    audio = []
    for r in chosen:
        x, rate = sf.read(root / r["path"], dtype="float32")
        assert rate == 16000 and x.ndim == 1 and rate // 2 <= len(x) <= 30 * rate, f"{r['id']}: 16 kHz mono, 0.5 to 30 seconds"
        audio.append(x)

    target = Target(a.model)
    draft = EchoDraft(a.draft, target, a.vocab)
    ane = NeuralEngineEncoder(a.ane, target.embed.weight.shape[1] * 32 // target.embed.bits, a.ane_python) if a.ane else None
    with_ane = Engine(target, draft, ane)
    mx.set_cache_limit(256 * 2**20)

    whole = WholeEngine(target, WholeHead(a.full, target), json.loads(Path(a.tables).read_text()), ane)
    guesses = {int(x.split("x")[0]): int(x.split("x")[1]) for x in a.guesses}
    pairs = [{f"static {b}": lambda b=b: static_batch.transcribe(target, audio, b),
              f"slots {b}": lambda b=b: with_ane.transcribe(audio, b, guesses[b]),
              f"full {b}": lambda b=b: whole.transcribe(audio, b)} for b in a.batch]
    print("rows and milliseconds of a pass:", [(r, round(m, 1)) for r, m in whole.sizes], flush=True)
    few = audio[:]
    audio[:] = few[: 2 * max(a.batch)]
    for runs in pairs:
        for f in runs.values():
            f()
    audio[:] = few

    done, texts, last = [], {}, 40
    for rep in range(a.reps):
        order = pairs[:]
        random.Random(rep).shuffle(order)
        for runs in order:
            names = names_in_order = list(runs)
            names = names[:]
            random.Random(f"{rep}{names[0]}").shuffle(names)
            for name in names:
                mx.clear_cache()
                time.sleep(max(a.min_rest, a.rest * last))
                tokens, stats = runs[name]()
                last = stats["seconds"]
                assert ane is None or ane.process.poll() is None, "the Neural Engine worker stopped"
                texts.setdefault((rep, names_in_order[0]), {})[name] = tokens
                alone = texts.setdefault("alone", tokens) if name == "static 1" else texts.get("alone")
                stats["differ"] = sum(x != y for x, y in zip(tokens, alone)) if alone else None
                done.append(dict(name=name, rep=rep, **stats))
                print(rep, name, round(last, 2), flush=True)
            json.dump(dict(device=mx.device_info()["device_name"], mlx=mx.__version__, model=Path(a.model).name,
                           draft=Path(a.draft).name, neural_engine=bool(ane), guesses=guesses, sizes=whole.sizes, batch=a.batch, rest=a.rest,
                           seconds_of_audio=sum(map(len, audio)) / 16000, ids=[[r["corpus"], r["id"]] for r in chosen], runs=done),
                      open(a.out, "w"))

    time_of = lambda name: {r["rep"]: r["seconds"] for r in done if r["name"] == name}
    print(f"\n{len(audio)} segments, {sum(map(len, audio)) / 960000:.1f} minutes")
    for runs in pairs:
        base = next(iter(runs))
        x = time_of(base)
        for name in runs:
            y = time_of(name)
            differ = max(sum(m != n for m, n in zip(texts[r, base][base], texts[r, base][name])) for r in x)
            print(f"{name:28s} {statistics.median(y.values()):8.2f} s  {statistics.median(x[r] / y[r] for r in x):5.2f}x  "
                  f"{differ} texts differ")


if __name__ == "__main__":
    main()
