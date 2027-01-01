"""The tables of the sections on EAGLE-3 and on larger batches, from data/eagle3 and data/large: python tables.py"""
import json
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
METHODS = ("ordinary", "slots", "eagle3", "echodraft", "full")


def slots_of(name):
    return int(name.split()[1].split("x")[0])


def eagle3():
    for path in sorted((DATA / "eagle3").glob("*.json")):
        d = json.loads(path.read_text())
        seconds = {}
        if "settings" in d:
            for name, r in d["settings"].items():
                seconds[name] = dict(enumerate(r["seconds"]))
        else:
            for r in d["runs"]:
                seconds.setdefault(r["name"], {})[r["rep"]] = r["seconds"]
        print(f"\n{path.stem}: seconds with EchoDraft and with EAGLE-3, and how much faster EchoDraft is")
        for name in sorted(seconds, key=slots_of):
            if name.startswith("slots"):
                slots = slots_of(name)
                others = [n for n in seconds if n.startswith("eagle3") and slots_of(n) == slots]
                other = min(others, key=lambda n: statistics.median(seconds[n].values()))
                ratio = statistics.median(seconds[other][i] / s for i, s in seconds[name].items())
                print(f"  {slots:3d} slots  {statistics.median(seconds[name].values()):6.2f}  "
                      f"{statistics.median(seconds[other].values()):6.2f}  {100 * (ratio - 1):+.1f}%")


def large():
    for path in sorted((DATA / "large").glob("*.json")):
        d = json.loads(path.read_text())
        print(f"\n{path.stem}: {d['device']}, {len(d['ids'])} segments, {d['seconds_of_audio'] / 60:.0f} minutes")
        if d["prompts_only"]:
            print(f"  encoder and prompts alone {statistics.median(d['prompts_only']):.2f} s")
        for slots in sorted({r["slots"] for r in d["runs"]}):
            times = {m: [r["seconds"] for r in d["runs"] if (r["method"], r["slots"]) == (m, slots)] for m in METHODS}
            middle = {m: statistics.median(v) for m, v in times.items() if v}
            base, best = middle.get("ordinary"), min(v for m, v in middle.items() if m not in METHODS[:2])
            print(f"  {slots:4d}  " + "  ".join(f"{m} {v:.2f}" for m, v in middle.items())
                  + (f"  best {base / best:.2f}x, from the draft {middle.get('slots', base) / best:.2f}x" if base else ""))


if __name__ == "__main__":
    eagle3()
    large()
