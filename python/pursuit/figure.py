"""Optional publication figure. Run after the standard-library report check."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parents[2] / "results/graph_policy"
with (folder / "by_map.csv").open() as f:
    rows = sorted((r for r in csv.DictReader(f) if r["split"] == "test"),
                  key=lambda r: float(r["gap_pp"]), reverse=True)
dark, teal, grey, rust = "#162e40", "#006e64", "#526674", "#aa4525"
fig, ax = plt.subplots(figsize=(10.2, 7.8))
fig.subplots_adjust(left=.222, right=.773, top=.79, bottom=.079)
fig.text(.034, .942, "P5 capture rate by layout", size=20, weight="bold", color=dark)
fig.text(.034, .899, "500 starts per layout   /   100 moves per pursuit   /   5 training seeds",
         color=grey, size=11)
ax.set_xlim(-2, 83)
ax.set_ylim(len(rows)-.5, -.5)
ax.set_xticks(range(0, 81, 20))
ax.xaxis.set_major_formatter(PercentFormatter(100))
ax.set_yticks(range(len(rows)), [r["map"] for r in rows])
ax.tick_params(axis="both", length=0, labelsize=10, pad=8, labelcolor=dark)
ax.tick_params(axis="x", bottom=False, top=True, labelbottom=False, labeltop=True, labelcolor=grey)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.grid(axis="x", color="#dfe6ea", linewidth=.75)
ax.set_axisbelow(True)
for x, label in [(.830, "Model"), (.885, "G4"), (.968, "Gap (pp)")]:
    fig.text(x, .807, label, ha="right", size=10, color=grey, weight="bold")
for i, r in enumerate(rows):
    model, g4, gap = [float(r[k]) for k in ("capture_pct", "g4_pct", "gap_pp")]
    ax.plot([model, g4], [i, i], color="#92c9c2" if gap > 0 else "#ddac95", lw=3)
    ax.scatter(g4, i, color=dark, marker="|", s=130, linewidths=2.3, zorder=4,
               label="Scripted G4" if i == 0 else None)
    ax.scatter(model, i, color=teal, s=47, zorder=3, label="Graph policy" if i == 0 else None)
    for x, value, color in [(.830, f"{model:.2f}%", teal), (.885, f"{g4:.1f}%", dark),
                            (.968, f"{gap:+.2f}", teal if gap >= 0 else rust)]:
        ax.text(x, i, value, ha="right", va="center", color=color, fontsize=10,
                transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData))
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles[::-1], labels[::-1], loc="upper right", bbox_to_anchor=(.977,.982),
           ncols=2, frameon=False, fontsize=10, columnspacing=.9, handletextpad=.25)
fig.text(.034, .024, "Gap = graph policy minus G4 in percentage points. Layouts are ordered by gap.",
         size=10, color=grey)
fig.savefig(folder / "capture_by_layout.png", dpi=160)
