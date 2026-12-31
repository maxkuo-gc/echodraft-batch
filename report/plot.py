"""Figures of the report as SVG, English and Chinese: python plot.py <folder with the json files> <output folder>"""
import json
import statistics
import sys
from pathlib import Path

from summarize import load, ratio

INK, GREY, BASE, OURS = "#222", "#666", "#b4b8bf", "#2f6096"
FONT = "Helvetica Neue, Helvetica, 'PingFang TC', 'Noto Sans TC', 'Microsoft JhengHei', Arial, sans-serif"
WORDS = {
    "en": dict(time="Seconds to transcribe 12 minutes of audio, Apple M5", base="Ordinary batching", ours="Slots with EchoDraft",
               batch="Segments decoded together", times="x",
               nvidia="Seconds to transcribe 12 minutes of audio, RTX 4060 Laptop GPU"),
    "zh": dict(time="轉寫 12 分鐘音訊所需秒數（Apple M5）", base="一般批次", ours="補位與 EchoDraft", batch="同時解碼的段數",
               times=" 倍", nvidia="轉寫 12 分鐘音訊所需秒數（RTX 4060 Laptop GPU）"),
}


def svg(width, height, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'font-family="{FONT}"><rect width="{width}" height="{height}" fill="#fff"/>{"".join(parts)}</svg>')


def text(x, y, s, size=22, fill=INK, anchor="start", bold=False):
    weight = ' font-weight="600"' if bold else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{weight}>{s}</text>'


def column(x, base, width, height, fill):
    """A bar standing on the axis: square at the axis, rounded at the data end."""
    r = min(4, height)
    return (f'<path d="M{x:.1f} {base} v{-(height - r):.1f} q0 {-r} {r} {-r} h{width - 2 * r:.1f} q{r} 0 {r} {r} '
            f'v{height - r:.1f} z" fill="{fill}"/>')


def pairs(title, panels, words):
    """One panel per model: for every batch size, ordinary batching and slots with EchoDraft side by side.
    panels: [(name, [(batch, ordinary seconds, our seconds, speedup)])]."""
    out, top, floor = [text(30, 40, title, 26, bold=True)], 150, 480
    for x, fill, name in ((30, BASE, words["base"]), (260, OURS, words["ours"])):
        out += [f'<rect x="{x}" y="64" width="18" height="18" rx="3" fill="{fill}"/>', text(x + 28, 80, name, 21)]
    for p, (name, sizes) in enumerate(panels):
        left = 30 + p * 610
        scale = (floor - top - 40) / max(base for _, base, _, _ in sizes)
        out.append(text(left, 128, name, 23, bold=True))
        out.append(f'<line x1="{left}" y1="{floor}" x2="{left + 560}" y2="{floor}" stroke="#999" stroke-width="1.5"/>')
        for j, (batch, base, ours, speed) in enumerate(sizes):
            x = left + 10 + j * 112
            for k, (v, fill) in enumerate(((base, BASE), (ours, OURS))):
                out.append(column(x + k * 46, floor, 44, v * scale, fill))
                out.append(text(x + k * 46 + 22, floor - v * scale - 8, f"{v:.1f}", 18, INK, "middle"))
            out += [text(x + 45, floor + 28, batch, 21, INK, "middle"),
                    text(x + 45, floor + 58, f"{speed:.2f}{words['times']}", 21, OURS, "middle", True)]
        out.append(text(left + 280, floor + 92, words["batch"], 20, GREY, "middle"))
    return svg(1240, 590, out)


def times(folder, words):
    panels = []
    for name, file in (("Qwen3-ASR-0.6B", "m5_0.6b.json"), ("Qwen3-ASR-1.7B", "m5_1.7b.json")):
        data, seconds = load(Path(folder) / file)
        middle = lambda n: statistics.median(seconds[n].values())
        panels.append((name, [(b, middle(f"static {b}"), middle(f"slots {b}"),
                               statistics.median(ratio(seconds, f"static {b}", f"slots {b}"))) for b in data["batch"]]))
    return pairs(words["time"], panels, words)


def nvidia(folder, words):
    panels = []
    for name, file in (("Qwen3-ASR-0.6B", "rtx4060_0.6b.json"), ("Qwen3-ASR-1.7B", "rtx4060_1.7b.json")):
        runs = json.loads((Path(folder) / file).read_text())["settings"]
        middle = {n: statistics.median(r["seconds"]) for n, r in runs.items() if r["fits"]}
        sizes = []
        for ours in ("1x7", "2x7", "4x7", "8x7", "16x5"):
            batch = ours.split("x")[0]
            base, v = middle[f"static {batch}"], middle[f"slots {ours}"]
            sizes.append((batch, base, v, base / v))
        panels.append((name, sizes))
    return pairs(words["nvidia"], panels, words)


if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    for language, words in WORDS.items():
        (target / f"times_{language}.svg").write_text(times(source, words))
        if (source / "rtx4060_1.7b.json").exists():
            (target / f"nvidia_{language}.svg").write_text(nvidia(source, words))
