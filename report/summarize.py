"""Tables from the timing files: python summarize.py data/m5_1.7b.json [...]

Speedup: the median over repetitions of ordinary batching divided by the run next to it. In brackets, every repetition."""
import json
import statistics
import sys


def load(path):
    data = json.load(open(path))
    seconds = {}
    for run in data["runs"]:
        seconds.setdefault(run["name"], {})[run["rep"]] = run["seconds"]
    return data, seconds


def ratio(seconds, base, name):
    return [seconds[base][r] / seconds[name][r] for r in sorted(seconds[name])]


def rows(data, seconds):
    """(batch, baseline name, {column: run name}) for every batch size, then the grouping by total length."""
    out = [(str(b), f"static {b}", f"slots {b}") for b in data["batch"]]
    if "static by seconds" in seconds:
        out.append(("by length", "static by seconds", f"slots {max(data['batch'])} (by seconds)"))
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        data, seconds = load(path)
        middle = lambda name: statistics.median(seconds[name].values())
        print(f"\n{path}: {data['device']}, {data['model']}, {len(data['ids'])} segments, {data['seconds_of_audio']:.0f} s of audio\n")
        print("| Batch | Ordinary batching | EchoDraft with slots | Speedup | Without the draft | Without the Neural Engine |")
        print("|---|---|---|---|---|---|")
        for label, base, ours in rows(data, seconds):
            x = ratio(seconds, base, ours)
            extra = [f"{middle(n):.2f} s, {statistics.median(ratio(seconds, base, n)):.2f}x" if n in seconds else ""
                     for n in (f"{ours}, no draft", f"{ours}, GPU only")]
            print(f"| {label} | {middle(base):.2f} s | {middle(ours):.2f} s | **{statistics.median(x):.2f}x** "
                  f"[{', '.join(f'{v:.2f}' for v in x)}] | {' | '.join(extra)} |")
