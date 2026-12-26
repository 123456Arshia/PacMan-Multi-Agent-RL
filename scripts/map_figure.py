"""Plot paired map-level capture differences. Run python3 scripts/map_figure.py."""
from collections import Counter
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

from paper_figures import (DATA, INK, OUT, ROOT, RUST, SLATE, TEAL, WIDTH,
                           canvas, label, rows, save)

PRIMARY = "horizon_il"
COMPARATORS = ("base", "qr", "flow")
FAMILIES = {"maze": "Maze", "rooms": "Rooms", "open": "Open arena"}
BOUNDARIES = {"yes": "Bordered", "no": "Wrapping"}


def map_effects():
    maps = [r for r in rows(ROOT / "maps/horizon/STATS.csv") if r["decision"] == "keep"]
    counts = Counter((r["family"], r["border"]) for r in maps)
    if counts != {(f, b): 2 for f in FAMILIES for b in BOUNDARIES}:
        raise ValueError("Expected two held-out maps in each family and boundary condition")
    maps.sort(key=lambda r: (list(FAMILIES).index(r["family"]), int(r["seed"])))
    names = {r["map"] for r in maps}
    policies = (PRIMARY, *COMPARATORS)
    captures = {}
    for r in rows(DATA / "by_map_seed.csv"):
        if r["policy"] not in policies:
            continue
        key = r["map"], r["policy"], int(r["seed"])
        wins = int(r["captures"])
        if key in captures or not 0 <= wins <= 200 or int(r["episodes"]) != 200:
            raise ValueError(f"Duplicate or invalid data for {key}")
        captures[key] = wins
    if len(names) != 12 or set(captures) != {
            (m, k, s) for m in names for k in policies for s in range(10)}:
        raise ValueError("Missing or unexpected map, policy or training seed")

    # Compare within each seed on 200 shared starts, then average across seeds.
    def difference(m, k):
        return mean((captures[m, PRIMARY, s] - captures[m, k, s]) / 2 for s in range(10))

    values = [[difference(r["map"], k) for k in COMPARATORS] for r in maps]
    totals = {(r["map"], r["policy"]): int(r["captures"]) for r in rows(DATA / "by_map.csv")}
    for m in names:
        for k in policies:
            if sum(captures[m, k, s] for s in range(10)) != totals[m, k]:
                raise ValueError(f"Map total mismatch for {m} and {k}")
    comparisons = {r["reference"]: r for r in rows(DATA / "paired.csv") if r["policy"] == PRIMARY}
    for k, deltas in zip(COMPARATORS, zip(*values)):
        ref = comparisons[k]
        if (abs(mean(deltas) - float(ref["delta_pp"])) > 1e-6
                or sum(d > 0 for d in deltas) != int(ref["maps_ahead"])
                or sum(d < 0 for d in deltas) != int(ref["maps_behind"])):
            raise ValueError(f"Paired summary mismatch for {k}")
    return maps, values


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def draw(maps, values):
    height, top, step, left, width = 368, 61, 19, 155, 272
    bottom = top + step * len(maps)
    fig, ax = canvas(height)
    label(ax, 5, 10, "Horizon-aware hybrid minus comparator", size=12, bold=True, align="left")
    label(ax, 5, 28, "Mean capture difference in percentage points across 10 paired training seeds",
          align="left", size=9.5, color=SLATE)

    # The main heatmap and the legend use the same symmetric, linear scale.
    palette = LinearSegmentedColormap.from_list("gain", [RUST, "white", TEAL], N=257)
    if max(abs(d) for row in values for d in row) > 60:
        raise ValueError("A map effect exceeds the legend limits")
    grid = fig.add_axes([left/WIDTH, (height-bottom)/height, width/WIDTH, (bottom-top)/height])
    legend = fig.add_axes([left/WIDTH, (height-332)/height, (width-4)/WIDTH, 6/height])
    sns.heatmap(values, cmap=palette, vmin=-60, vmax=60, linewidths=.65, linecolor="white",
                xticklabels=False, yticklabels=False, ax=grid, cbar_ax=legend,
                cbar_kws=dict(orientation="horizontal", ticks=[-60, -40, -20, 0, 20, 40, 60]))
    gradient = grid.collections[0].colorbar.solids
    gradient.set_rasterized(False)
    gradient.set_edgecolor('face')
    legend.tick_params(length=0, pad=3, labelsize=8.5, colors=SLATE)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            label(grid, j+.5, i+.5, signed(value), size=9.5,
                  color="white" if abs(value) > 39 else INK, bold=True)

    for x, title in ((5, "Family"), (65, "Boundary"), (121, "Map")):
        label(ax, x, 49, title, align="left", bold=True)
    for i, row in enumerate(maps):
        y = top + step * (i+.5)
        if i % 4 == 0:
            label(ax, 5, y+1.5*step, FAMILIES[row["family"]], align="left", bold=True, size=8.7)
        label(ax, 65, y, BOUNDARIES[row["border"]], align="left", size=8.6)
        label(ax, 121, y, row["seed"], align="left")
    for i in (0, 4, 8, 12):
        y = top + step*i
        ax.hlines(y, 5, left, lw=.75, color="#BFCED9")
        grid.axhline(i, lw=.75, color="#BFCED9", clip_on=False)

    label(ax, 5, bottom+13, "All 12 maps", bold=True, align="left")
    for j, title in enumerate(("Original hybrid", "QR-DQN", "Flow matching")):
        x = left + width*(j+.5)/3
        label(ax, x, 49, title, bold=True)
        label(ax, x, bottom+13, signed(mean(row[j] for row in values)), bold=True, size=9.5)
    ax.hlines(bottom+26, 5, 427, lw=.75, color="#BFCED9")
    label(ax, 5, 331, "200 common starts per map", size=8.6, align="left", color=SLATE)
    label(ax, 5, 347, "Map IDs are generator seeds", size=8.6, align="left", color=SLATE)
    label(ax, left, 358, "Comparator higher", size=8.5, align="left", color=RUST, bold=True)
    label(ax, 427, 358, "Horizon-aware hybrid higher", size=8.5, align="right", color=TEAL, bold=True)
    save(fig, "map_effects")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans", rc={"pdf.fonttype": 42, "ps.fonttype": 42})
    draw(*map_effects())
