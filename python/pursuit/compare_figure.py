"""Optional static comparison of capture rates and seed dispersion."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[2]
LABELS = {"il": "Imitation", "dqn": "DQN", "qr": "QR-DQN",
          "warm_qr": "IL → QR-DQN", "il_greedy": "IL, no memory"}
DARK, GREY, TEAL, BLUE = "#162f43", "#486174", "#006e64", "#25588a"


def draw(folder):
    with (folder / "summary.csv").open() as f:
        summary = {(r["split"], r["policy"]): r for r in csv.DictReader(f)}
    with (folder / "by_seed.csv").open() as f:
        runs = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.9), sharey=True)
    fig.subplots_adjust(top=.715, bottom=.21, left=.162, right=.907, wspace=.34)
    fig.text(.023, .928, "P5 capture rates across five training seeds", color=DARK, weight="bold", size=19)
    fig.text(.023, .865, "Each circle represents one run. Diamonds mark the five-seed mean.",
             size=11, color=GREY)
    maximum = max(50, 10*(int(max(float(r["capture_pct"]) for r in runs))//10 + 1))
    for ax, key, title in zip(axes, ("val", "test"), ("Validation · 6 layouts", "Benchmark · 15 layouts")):
        ax.set_title(title, size=13, loc="left", pad=11, color=DARK, weight="bold")
        ax.set_xlim(-1.5, maximum)
        ax.set_ylim(4.60, -.56)
        ax.set_xticks(range(0, maximum+1, 10))
        ax.set_yticks(range(5), LABELS.values())
        ax.xaxis.set_major_formatter(PercentFormatter(100))
        ax.tick_params(axis="x", length=0, labelsize=10, pad=8, labelcolor=GREY)
        ax.tick_params(axis="y", length=0, labelsize=11, pad=11, labelcolor=DARK)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color="#dee6eb", linewidth=.7)
        ax.set_axisbelow(True)
        ax.axhline(3.55, color="#c9d4dc", lw=1)
        base = float(summary[key, "il"]["g4_pct"])
        ax.axvline(base, color="#ae5a26", lw=1.4, linestyle="--")
        for i, name in enumerate(LABELS):
            color = TEAL if name == "warm_qr" else (GREY if i == 4 else BLUE)
            values = [float(r["capture_pct"]) for r in runs if r["policy"] == name and r["split"] == key]
            for seed, value in enumerate(values):
                ax.scatter(value, i+(seed-2)*.108, s=40, marker="o", alpha=.68,
                           edgecolors="none", color=color, zorder=2)
            avg = float(summary[key, name]["capture_pct"])
            ax.scatter(avg, i, marker="D", s=49, color=DARK, edgecolor="white", lw=.8, zorder=3)
            ax.text(1.036, i, f"{avg:.2f}%", transform=ax.get_yaxis_transform(), size=11,
                    va="center", color=DARK, weight="bold")
    handles = [Line2D([], [], marker="o", ms=7, color=BLUE, linestyle="", label="Training run"),
               Line2D([], [], marker="D", ms=6, color=DARK, linestyle="", label="Mean capture rate"),
               Line2D([], [], color="#ae5a26", lw=1.4, linestyle="--", label="Scripted G4")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.015, .052),
               ncols=3, frameon=False, fontsize=10)
    fig.text(.024, .025, "IL = imitation learning. The last row uses the same IL weights with the repeat penalty disabled.",
             size=10, color=GREY)
    fig.savefig(folder / "capture.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT/"results/four_way")
    draw(parser.parse_args().dir)
