"""Draw seed-level capture and the primary by-map comparison from verified data."""
import argparse
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

from flow_report import report, ROOT

INK = "#16314A"
MUTED = "#50677B"
GRID = "#E1E7EC"
FLOW = "#007667"
BASE = "#486998"
LOSS = "#B64922"


def draw(folder):
    tables = report(folder, check=True)
    means = {r["policy"]: r["capture_pct"] for r in tables["summary"]}
    by_seed = {(r["policy"], r["seed"]): r["capture_pct"] for r in tables["by_seed"]}
    by_map = {(r["policy"], r["map"]): r["capture_pct"] for r in tables["by_map"]}
    maps = [r["map"] for r in tables["by_map"] if r["policy"] == "gnn_warm_flow"]
    diffs = [by_map["gnn_warm_flow", m] - by_map["gnn_warm_qr", m] for m in maps]
    order = [
        ("gnn_il", "Imitation"),
        ("gnn_warm_flow", "IL → Flow"), ("gnn_warm_qr", "IL → QR-DQN"),
        ("gnn_warm_dqn", "IL → Double DQN"),
        ("gnn_flow", "Flow"), ("gnn_qr", "QR-DQN"), ("gnn_dqn", "Double DQN")
    ]
    fig = plt.figure(figsize=(13.4, 7.3), facecolor="white")
    left = fig.add_axes([.148, .187, .30, .551])
    right = fig.add_axes([.670, .187, .291, .551])
    fig.text(.035, .914, "Flow matching for two-agent pursuit", size=22, color=INK, weight="bold")
    fig.text(.036, .86, "GNN controllers against P5   /   10 training seeds   /   12 layouts   /   200 shared starts per layout",
             size=11.7, color=MUTED)
    fig.text(.036, .776, "A     Capture within 100 moves", size=13.4, weight="bold", color=INK)
    fig.text(.556, .776, "B     IL → Flow minus IL → QR-DQN", size=13.4, weight="bold", color=INK)
    for ax in (left, right):
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.tick_params(length=0, axis="x", pad=7, labelcolor=MUTED, labelsize=10)
        ax.tick_params(length=0, axis="y", pad=10, labelcolor=INK, labelsize=10.6)
    left.set_ylim(6.55, -.55)
    lo = 10 * math.floor((min(by_seed.values())-1)/10)
    hi = 10 * math.ceil((max(by_seed.values())+1)/10)
    left.set_xlim(max(-1, lo), min(101, hi))
    left.set_yticks(range(len(order)), [label for _, label in order])
    left.xaxis.set_major_locator(MaxNLocator(5))
    left.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for y in (.5, 3.5):
        left.axhline(y, color=GRID, lw=1)
    left.axvline(means["G4"], color=MUTED, ls="--", lw=1)
    left.text(means["G4"] + .9, -.11, f'G4 {means["G4"]:.1f}%', color=MUTED, size=9)
    for i, (policy, _) in enumerate(order):
        col = FLOW if policy.endswith("flow") else BASE
        values = [by_seed[policy, s] for s in range(10)]
        left.scatter(values, [i+(s-4.5)*.046 for s in range(10)], color=col, s=28, alpha=.58,
                     lw=0, zorder=2)
        left.scatter(means[policy], i, color=col, marker="D", edgecolor="white", lw=1,
                     s=72, zorder=3)
        left.text(1.03, i, f"{means[policy]:.2f}%", transform=left.get_yaxis_transform(),
                  va="center", color=col, weight="bold", fontsize=10.5)
    bound = max(5, 5 * math.ceil(max(map(abs, diffs))*1.32/5))
    right.set_xlim(-bound, bound)
    right.set_ylim(11.6, -.6)
    right.set_yticks(range(len(maps)), [m.replace("_s", " ").replace("_nb", " W").replace("_b", " B").title()
                                       for m in maps])
    right.xaxis.set_major_locator(MaxNLocator(6, symmetric=True, integer=True))
    for y in (3.5, 7.5):
        right.axhline(y, color=GRID, lw=1)
    right.axvline(0, color=MUTED, lw=1)
    for i, value in enumerate(diffs):
        col = FLOW if value >= 0 else LOSS
        right.barh(i, value, color=col, height=.49)
        right.text(value + math.copysign(bound*.035, value), i, f"{value:+.2f}",
                   ha="left" if value >= 0 else "right", va="center", fontsize=9.3, color=col)
    fig.text(.036, .088, "Each dot is a seed. Diamonds show the mean.", size=10.6, color=INK)
    fig.text(.036, .044, "IL denotes imitation learning. RL policies act greedily.", size=10.1, color=MUTED)
    fig.text(.556, .088, "Difference in capture rate, percentage points", size=10.6, color=INK)
    fig.text(.556, .044, "B denotes a bordered map and W a wrapping map.", size=10.1, color=MUTED)
    fig.savefig(folder/"capture.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT/"results/flow")
    draw(parser.parse_args().dir)
