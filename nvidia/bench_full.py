"""Time ordinary batching, EchoDraft and EchoDraft-Full on the same segments.

    python bench.py segments.jsonl --model Qwen/Qwen3-ASR-1.7B --draft echodraft --vocab ../vocab/1.7b.json \\
        --static 1 8 16 24 --slots 1x7 16x0 16x5 --out result.json

segments.jsonl: one {"id", "corpus", "path"} per line; 16 kHz mono files of 0.5 to 30 seconds. "16x5" is 16 slots with 5
guesses per round. Every setting runs in its own process, so that no other engine takes memory, and all settings are visited
once forwards and once backwards. Ordinary batching uses the same graphs and kernels, without the draft and without refill."""
import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def child(a, setting):
    import numpy as np
    import soundfile as sf
    import torch

    from echodraft_batch.engine import Engine
    from echodraft_batch.models import EchoDraft, Target
    from echodraft_batch.whole import WholeEngine, WholeHead

    audios = []
    for path in json.loads(sys.stdin.read()):
        x, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and x.ndim == 1 and rate // 2 <= len(x) <= 30 * rate, f"{path}: 16 kHz mono, 0.5 to 30 seconds"
        audios.append(np.ascontiguousarray(x))
    kind, size = setting.split()
    slots, guesses = map(int, (size if "x" in size else f"{size}x0").split("x"))
    target = Target(a.model)
    draft = None
    if guesses:
        draft = EchoDraft(a.draft, target, a.vocab)
    if kind == "full":
        engine = WholeEngine(target, WholeHead(a.full, target), json.loads(Path(a.tables).read_text()), ((slots, 704),))
    else:
        engine = Engine(target, draft, slots, guesses)
    refill = () if kind == "full" else (kind != "static",)
    engine.transcribe(audios, *refill)  # warm up with the lengths and groups of the timed runs
    runs = []
    for _ in range(a.reps):
        written, stats = engine.transcribe(audios, *refill)
        runs.append(stats)
        time.sleep(1)
    free, total = torch.cuda.mem_get_info()
    print("RESULT " + json.dumps(dict(runs=runs, tokens=written, peak_gib=torch.cuda.max_memory_reserved() / 2**30,
                                      in_use_gib=(total - free) / 2**30, card_gib=total / 2**30, device=torch.cuda.get_device_name(), torch=torch.__version__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segments")
    p.add_argument("--model", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--full", required=True, help="folder of the EchoDraft-Full head")
    p.add_argument("--tables", required=True, help="json with the calibration of its probabilities")
    p.add_argument("--vocab")
    p.add_argument("--static", type=int, nargs="*", default=[1, 8, 16, 24])
    p.add_argument("--slots", nargs="*", default=["1x7", "16x0", "16x5"])
    p.add_argument("--full-slots", type=int, nargs="*", default=[], help="numbers of slots with EchoDraft-Full")
    p.add_argument("--reps", type=int, default=2, help="timed runs per process; every setting gets two processes")
    p.add_argument("--corpora", nargs="+")
    p.add_argument("--skip", type=int, default=0, help="leave out the first N segments of every corpus")
    p.add_argument("--take", type=int, default=10**9, help="use at most N segments of every corpus")
    p.add_argument("--out", required=False)
    p.add_argument("--child", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        return child(a, a.child)

    root, groups = Path(a.segments).resolve().parent, {}
    for line in open(a.segments):
        r = json.loads(line)
        if not a.corpora or r["corpus"] in a.corpora:
            groups.setdefault(r["corpus"], []).append(r)
    chosen = [r for rows in groups.values() for r in rows[a.skip : a.skip + a.take]]
    random.Random(0).shuffle(chosen)
    paths = json.dumps([str(root / r["path"]) for r in chosen])

    sizes = sorted({*a.static, *a.full_slots, *(int(x.split("x")[0]) for x in a.slots)})  # methods of one size run next to each other
    settings = [x for b in sizes for x in ([f"static {b}"] if b in a.static else []) + [f"slots {x}" for x in a.slots if int(x.split("x")[0]) == b]
                + ([f"full {b}"] if b in a.full_slots else [])]
    seconds, results, failed = {s: [] for s in settings}, {}, set()
    for setting in settings + settings[::-1]:
        done = subprocess.run([sys.executable, *sys.argv, "--child", setting], input=paths, text=True, capture_output=True)
        line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT ")), None)
        if line is None:
            print(f"{setting}: failed\n{done.stderr[-2000:]}", flush=True)
            failed.add(setting)
            continue
        r = json.loads(line[7:])
        results[setting] = {**r, "peak_gib": max(r["peak_gib"], results.get(setting, r)["peak_gib"])}
        seconds[setting] += [x["seconds"] for x in r["runs"]]
        print(setting, [round(x["seconds"], 2) for x in r["runs"]], f"{r['peak_gib']:.1f} GiB", flush=True)

    # Windows moves memory that does not fit to the host without an error, and everything becomes slow.
    fits = {s: r["peak_gib"] < r["card_gib"] - 0.4 for s, r in results.items()}
    middle = {s: statistics.median(v) for s, v in seconds.items() if v}
    best = min((middle[s] for s in results if s.startswith("static") and fits[s]), default=None)
    print(f"\n{len(chosen)} segments; speedups are against the fastest ordinary batching that fits the card")
    for s, r in results.items():
        same = s.split()[1].split("x")[0]
        base = middle[f"static {same}"] if fits.get(f"static {same}") else None
        if "static 1" in results:
            r["differ"] = sum(x != y for x, y in zip(r["tokens"], results["static 1"]["tokens"]))
        print(f"{s:12s} {middle[s]:7.2f} s [{min(seconds[s]):.2f}, {max(seconds[s]):.2f}]  "
              f"{r['peak_gib']:4.1f} GiB{'' if fits[s] else ', does not fit'}  "
              + (f"{best / middle[s]:5.2f}x  " if best else "") + (f"same size {base / middle[s]:5.2f}x  " if base else "")
              + (f"{r['differ']} texts differ from batch 1" if "differ" in r else "") + ("  ONE PROCESS FAILED" if s in failed else ""))
    if a.out:
        first = next(iter(results.values()))
        rows = {s: dict(seconds=seconds[s], rounds=r["runs"][-1]["rounds"], slots_in_use=r["runs"][-1].get("slots_in_use"), rows=r["runs"][-1].get("rows"), checks=r["runs"][-1].get("checks"),
                        peak_gib=r["peak_gib"], in_use_gib=r["in_use_gib"], fits=fits[s], texts_differ=r.get("differ"),
                        failed=s in failed) for s, r in results.items()}
        json.dump(dict(device=first["device"], card_gib=first["card_gib"], torch=first["torch"], model=Path(a.model).name,
                       ids=[[r["corpus"], r["id"]] for r in chosen], settings=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
