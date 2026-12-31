"""Build the paper's two figures from the checked horizon summaries.

Run python3 scripts/paper_figures.py from the project root. No GPU or training
dependencies are needed. Outputs are vector PDFs with 360 dpi PNG previews in build/paper/figures.
"""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/horizon"
OUT = ROOT / "build/paper/figures"
LABELS = {
    "base": "Original hybrid",
    "clock": "Time input",
    "nstep": "Five-step targets",
    "imitate": "Teacher KL",
    "priority": "Prioritized replay",
    "calibrate": "Brier loss",
    "mask": "Feasible-time mask",
    "clock_il": "Time + KL",
    "horizon_il": "Time + KL + mask",
    "full": "All six changes",
    "qr": "QR-DQN",
    "flow": "Grid flow",
}
INK, SLATE, TEAL, BLUE, RUST = sns.color_palette(
    ["#172E43", "#50697D", "#00735D", "#2F54AC", "#A94612"]
)
COLORS = {"base": INK, "horizon_il": TEAL, "qr": BLUE, "flow": RUST}
WIDTH = 432  # 6 inches at 72 points/inch


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def frozen_teacher():
    """Capture of the imitation teachers on the same starts, played without any RL."""
    r, = (r for r in rows(ROOT / "results/controls/evaders.csv")
          if (r["split"], r["evader"], r["controller"]) == ("horizon12", "P5", "greedy"))
    return float(r["capture_pct"])


def load_data():
    run = json.loads((DATA / "run.json").read_text())
    inputs = rows(ROOT / "maps/horizon/STATS.csv")
    design = Counter((r["family"], r["border"]) for r in inputs if r["decision"] == "keep")
    if (list(LABELS) != run["policies"] or run["seeds"] != list(range(10))
            or run["batches"] * run["transitions_per_batch"] != 122880
            or design != {(f, b): 2 for f in ("maze", "rooms", "open") for b in ("yes", "no")}):
        raise ValueError("The figure labels require the frozen study design")
    summary = {r["policy"]: r for r in rows(DATA / "summary.csv")}
    raw = rows(DATA / "by_seed.csv")
    groups = {}
    for key in LABELS:
        runs = sorted((r for r in raw if r["policy"] == key), key=lambda r: int(r["seed"]))
        rates = [100 * int(r["captures"]) / int(r["episodes"]) for r in runs]
        ref = summary[key]
        if ([int(r["seed"]) for r in runs] != run["seeds"]
                or any(int(r["episodes"]) != 2400 for r in runs)
                or abs(mean(rates) - float(ref["capture_pct"])) > 1e-6
                or abs(stdev(rates) - float(ref["seed_sd_pp"])) > 1e-6):
            raise ValueError(f"Inconsistent data for {key}")
        groups[key] = rates
    return groups, float(summary["G4"]["capture_pct"])


def canvas(height):
    """Use points for layout so all labels retain their print size."""
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=360)
    plt.close(fig)


def label(ax, x, y, text, *, color=INK, align="center", size=9, bold=False):
    ax.text(x, y, text, va="center", ha=align, color=color, fontsize=size,
            fontweight="bold" if bold else "normal", linespacing=1.28)


def swarm(xs, center):
    """Separate circles only vertically, reserving space for the mean diamond."""
    occupied = [(center, 0, 4.85)]
    for x in sorted(xs, key=lambda x: abs(x - center)):
        for i in range(51):
            dy = ((i + 1) // 2) * .5 * (-1 if i % 2 else 1)
            if all((x-a)**2 + (dy-b)**2 >= d*d for a, b, d in occupied):
                yield x, dy
                occupied.append((x, dy, 3.3))
                break
        else:
            raise ValueError("Point density exceeds the available row height")


def ablation(groups, g4, teacher):
    fig, ax = canvas(373)
    def x(pct):
        return 111 + pct * 2.97

    ax.scatter(8, 10, s=11, color=SLATE, lw=0)
    label(ax, 15, 10, "One seed", align="left")
    ax.scatter(71, 10, marker="D", s=19, color=INK, lw=0)
    label(ax, 79, 10, "Mean", align="left")
    ax.plot([116, 137], [10, 10], color=SLATE, ls=(0, (3, 2)), lw=1.1)
    label(ax, 142, 10, f"Scripted G4 ({g4:.2f}%)", align="left")
    ax.plot([256, 277], [10, 10], color=INK, lw=1.4)
    label(ax, 282, 10, f"Frozen teacher, no RL ({teacher:.2f}%)", align="left")
    label(ax, 4, 30, "Method", bold=True, align="left")
    label(ax, x(40), 30, "Capture rate (%)", bold=True)
    label(ax, 381, 29.5, "Mean\n(%)", bold=True, size=8.5)
    label(ax, 416, 29.5, "SD\n(pp)", bold=True, size=8.5)
    for tick in range(0, 81, 10):
        ax.vlines(x(tick), 42, 351, lw=.55, color="#D6E0E6")
        label(ax, x(tick), 362, str(tick), color=SLATE)
    ax.vlines(x(g4), 42, 351, lw=1.0, linestyles=(0, (3, 2)), color=SLATE)
    ax.vlines(x(teacher), 42, 351, lw=1.4, color=INK)
    ys = [54 + 24*i + 7*sum(i >= j for j in (1, 7, 10)) for i in range(12)]
    for y in [42, *[(ys[i-1]+ys[i])/2 for i in (1, 7, 10)], 351]:
        ax.hlines(y, 4, 428, lw=.75, color="#BFCED9")

    circles = []
    for (key, rates), y in zip(groups.items(), ys):
        color = COLORS.get(key, SLATE)
        average = mean(rates)
        label(ax, 4, y, LABELS[key], color=COLORS.get(key, INK), align="left", bold=key in COLORS)
        label(ax, 396, y, f"{average:.2f}", align="right", color=color, bold=True)
        label(ax, 428, y, f"{stdev(rates):.2f}", align="right")
        circles.extend((a, y+b, key) for a, b in swarm([x(v) for v in rates], x(average)))
        ax.scatter(x(average), y, color=color, s=19, marker="D",
                   edgecolor="white", lw=.5, zorder=4)
    xx, yy, names = zip(*circles)
    palette = {k: sns.light_palette(COLORS.get(k, SLATE), n_colors=5)[3] for k in LABELS}
    sns.scatterplot(x=xx, y=yy, hue=names, palette=palette, s=11, edgecolor="white",
                    linewidth=.3, legend=False, ax=ax, zorder=3)
    save(fig, "ablation")


def design():
    fig, ax = canvas(239)

    def box(left, right, top, height, title, text, color=INK):
        ax.add_patch(Rectangle((left, top), right-left, height, lw=.85, fc="white",
                               ec=sns.light_palette(color, n_colors=5)[3]))
        mid = (left+right)/2
        label(ax, mid, top+11, title, color=color, bold=True, size=9.5)
        label(ax, mid, top+(height+15)/2, text, size=8.8)

    def arrow(x, y, end):
        ax.add_patch(FancyArrowPatch((x, y+1), (x, end-1), arrowstyle="-|>",
                                     lw=1.05, mutation_scale=8, color=SLATE))

    box(4, 210, 3, 44, "24 training layouts",
        "One imitation teacher per seed\nMatched layout order and start streams", BLUE)
    box(222, 428, 3, 44, "12 new layouts, same generators",
        "Mazes, rooms and open arenas\nTwo layouts per family and boundary type", TEAL)
    box(4, 210, 62, 55, "12 methods × 10 training seeds",
        "122,880 transitions per model\n1,920 optimizer updates per model\nFreeze all 120 final checkpoints", BLUE)
    box(222, 428, 62, 55, "12 layouts × 200 starts",
        "2,400 cases shared by every model\nFixed evader tie breaks\nScripted G4 and oracle references", TEAL)
    box(4, 428, 132, 40, "120 models × 2,400 cases = 288,000 evaluation episodes",
        "Greedy joint decisions against P5 for at most 100 simultaneous moves")
    box(4, 210, 187, 48, "Capture within 100 moves",
        "Ten paired seed differences\n95% Student t intervals on fixed maps")
    box(222, 428, 187, 48, "First-action forecasts",
        "Return CRPS for every method\nCapture Brier score for hybrids")
    for x in (107, 325):
        for y, end in ((47, 62), (117, 132), (172, 187)):
            arrow(x, y, end)
    save(fig, "design")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans", rc={"pdf.fonttype": 42, "ps.fonttype": 42})
    ablation(*load_data(), frozen_teacher())
    design()
