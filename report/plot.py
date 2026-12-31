"""Figures of the report as SVG, English and Chinese: python plot.py <folder with the json files> <output folder>"""
import json
import statistics
import sys
from pathlib import Path

from summarize import load, ratio

INK, GREY, BASE, OURS, LIGHT = "#222", "#666", "#b4b8bf", "#2f6096", "#e4e6ea"
FONT = "Helvetica Neue, Helvetica, 'PingFang TC', 'Noto Sans TC', 'Microsoft JhengHei', Arial, sans-serif"
WORDS = {
    "en": dict(time="Seconds to transcribe 12 minutes of audio, Apple M5", base="Ordinary batching", ours="Slots with EchoDraft",
               batch="Segments decoded together", static="Ordinary batching", slots="Slots", wait="Waiting for the longest segment",
               refill="A finished segment is replaced at once.", clock="time (schematic)", times="x",
               drafted="In each round, Qwen checks several guesses per slot.",
               nvidia="Seconds to transcribe 12 minutes of audio, RTX 4060 Laptop GPU"),
    "zh": dict(time="轉寫 12 分鐘音訊所需秒數（Apple M5）", base="一般批次", ours="補位與 EchoDraft", batch="同時解碼的段數",
               static="一般批次", slots="補位", wait="等待最長的一段", refill="一段結束後，立即由下一段遞補。", clock="時間（示意）", times=" 倍",
               drafted="每一輪由 Qwen 驗證每個位置的多個預測。", nvidia="轉寫 12 分鐘音訊所需秒數（RTX 4060 Laptop GPU）"),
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


def schedule(words):
    """Which slot works on which segment. The lengths are an illustration, not a measurement."""
    lengths = [3, 5, 6, 10, 4, 7, 8, 9, 2, 6, 5, 7]
    unit, row, out = 21, 44, []

    def block(x, y, n, fill, label=""):
        return [f'<rect x="{x + 1}" y="{y}" width="{n * unit - 2:.1f}" height="{row - 10}" rx="4" fill="{fill}"/>',
                text(x + n * unit / 2, y + 24, label, 18, "#fff" if fill == OURS else INK, "middle")]

    out.append(text(30, 40, words["static"], 24, bold=True))
    order, x, y0 = sorted(range(12), key=lambda i: lengths[i]), 30, 62
    for g in range(0, 12, 4):
        group = order[g : g + 4]
        longest = max(lengths[i] for i in group)
        for r, i in enumerate(group):
            out += block(x, y0 + r * row, lengths[i], BASE, i + 1)
            if longest > lengths[i]:
                out += block(x + lengths[i] * unit, y0 + r * row, longest - lengths[i], LIGHT)
        x += longest * unit + 6
    end = x
    out += [f'<rect x="{end + 24}" y="{y0 + 2}" width="30" height="{row - 14}" rx="4" fill="{LIGHT}"/>', text(end + 64, y0 + 24, words["wait"], 20, GREY)]
    y1 = y0 + 4 * row + 60
    out.append(text(30, y1 - 22, words["slots"], 24, bold=True))
    free = [0.0] * 4
    for i in range(12):
        r = min(range(4), key=lambda s: (free[s], s))
        n = lengths[i] / 2.4
        out += block(30 + free[r] * unit, y1 + r * row, n, OURS, i + 1)
        free[r] += n
    right = 30 + max(free) * unit
    out += [text(right + 30, y1 + 24, words["refill"], 20, GREY), text(right + 30, y1 + 24 + row, words["drafted"], 20, GREY)]
    bottom = y1 + 4 * row + 14
    out += [f'<line x1="30" y1="{bottom}" x2="{end}" y2="{bottom}" stroke="#999" stroke-width="1.5"/>',
            f'<path d="M{end} {bottom - 5} l10 5 l-10 5 z" fill="#999"/>', text(end + 20, bottom + 6, words["clock"], 19, GREY)]
    return svg(980, bottom + 24, out)


if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    target.mkdir(parents=True, exist_ok=True)
    for language, words in WORDS.items():
        (target / f"times_{language}.svg").write_text(times(source, words))
        (target / f"schedule_{language}.svg").write_text(schedule(words))
        if (source / "rtx4060_1.7b.json").exists():
            (target / f"nvidia_{language}.svg").write_text(nvidia(source, words))
