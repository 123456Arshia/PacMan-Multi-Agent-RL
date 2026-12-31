"""Draw the matched-controls figures from the committed tables.

Run python3 scripts/controls_figure.py after controls_report.py and known_vs_new.py. Writes vector PDFs
and 360 dpi PNGs to build/paper/figures. Direct labels or line styles distinguish
comparisons in grayscale.
"""
import csv
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

import controls_report as report
import known_vs_new

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controls"
OUT = ROOT / "build/paper/figures"
INK, MUTED, GRID = "#172E43", "#50697D", "#DDE5EA"
CRITICS = {"hybrid": ("Hybrid", "#00856B"), "qr": ("QR-DQN", "#3B62C4"), "flow": ("Grid flow", "#B8500F")}
CHANGES = (("", "Neither"), ("_n5", "Five-step targets"), ("_kl", "Teacher penalty"), ("_n5_kl", "Both"))
REF = dict(color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)


def rows(name):
    with (DATA/f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def style(ax, xlabel=None, ylabel=None, axis="x"):
    ax.spines[:].set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8, labelcolor=INK)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK)


def save(fig, name):
    fig.savefig(OUT/f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT/f"{name}.png", dpi=360)
    plt.close(fig)


def known_new():
    """Capture on training maps and new maps, by map type, for the teacher and the leading hybrid."""
    with (ROOT/"results/known_vs_new.csv").open() as f:
        data = {(r["controller"], r["maps"]): r for r in csv.DictReader(f)}
    types = (("all", "All maps"), ("maze", "Mazes"), ("rooms", "Rooms"), ("open", "Open arenas"))
    sides = (("known", "24 training maps", "#3457A8", "white", -.17), ("new", "36 new maps", "#B8500F", "#B8500F", .17))
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=.145, right=.97, top=.755, bottom=.17, wspace=.15)
    for ax, (key, title) in zip(axes, (("teacher", "Frozen imitation teacher"), ("hybrid_n5", "Fine-tuned five-step hybrid"))):
        style(ax)
        ax.set_xlim(20, 100)
        ax.set_xticks([20, 40, 60, 80, 100])
        ax.set_ylim(3.55, -.55)
        ax.set_yticks(range(4), [label for _, label in types])
        ax.axhline(.5, color=GRID, lw=.9)
        ax.set_title(title, fontsize=9, color=INK, fontweight="bold", loc="left", pad=5)
        for i, (family, _) in enumerate(types):
            for side, _, color, face, shift in sides:
                value, low, high = (float(data[key, family][f"{side}_{k}"]) for k in ("pct", "low", "high"))
                if not 20 < low <= value <= high < 92:
                    raise ValueError("Capture rate outside the plotted range")
                ax.plot([low, high], [i+shift]*2, color=color, lw=1.4, solid_capstyle="round")
                ax.plot(value, i+shift, "o", color=color, mfc=face, ms=5, mew=1.3, zorder=3)
                ax.text(high+1.8, i+shift, f"{value:.1f}", va="center", fontsize=7.6, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    fig.supxlabel("Games won within 100 moves (%)", fontsize=8.5, color=INK, x=.565, y=.015)
    handles = [Line2D([], [], color=color, marker="o", ms=5, mfc=face, mew=1.3, lw=1.4) for _, _, color, face, _ in sides]
    fig.legend(handles, [label for _, label, *_ in sides], loc="upper left", bbox_to_anchor=(.125, 1.01), ncol=2,
               frameon=False, fontsize=8, labelcolor=INK, columnspacing=1.6)
    save(fig, "known_new")


def factorial():
    """Show paired differences from the greedy teacher for the 3 × 2 × 2 design."""
    data = {(r["policy"], int(r["budget"])): tuple(float(r[k]) for k in ("delta_pp", "low_pp", "high_pp"))
            for r in rows("contrasts") if r["split"] == "new36" and r["evader"] == "P5"
            and r["source"] == "matched" and r["question"] == "frozen_teacher" and r["reference"] == "greedy"}
    teacher = next(float(r["capture_pct"]) for r in rows("capture")
                   if r["split"] == "new36" and r["controller"] == "greedy")
    fig = plt.figure(figsize=(6, 3.75))
    fig.text(.012, .949, f"Capture difference from the frozen greedy teacher ({teacher:.1f}%)",
             color=INK, fontsize=10, weight="bold")
    fig.text(.012, .893, "Percentage points on 36 held-out maps against P5. Positive values favor fine-tuning.",
             color=MUTED, fontsize=8.1)
    for x, heading in ((.012, "Critic"), (.143, "Change")):
        fig.text(x, .814, heading, fontsize=8.5, color=INK, weight="bold")
    for left, budget, label, color in ((.303, 48, "122,880 moves", "#3457A8"),
                                       (.663, 192, "491,520 moves", "#00735D")):
        ax = fig.add_axes([left, .125, .243, .654], facecolor="none")
        style(ax)
        ax.set_xlim(-34, 10)
        ax.set_xticks([-30, -20, -10, 0, 10], ["−30", "−20", "−10", "0", "+10"])
        ax.set_ylim(12.5, -.5)
        ax.set_yticks([])
        ax.axvline(0, color=MUTED, lw=1)
        fig.text(left, .814, label, fontsize=8.5, weight="bold", color=color)
        # Place row labels and estimates on a common baseline with the points.
        transform = blended_transform_factory(fig.transFigure, ax.transData)
        for i, (critic, title) in enumerate((("hybrid", "Hybrid"), ("qr", "QR-DQN"), ("flow", "Grid flow"))):
            y = i * 4.5
            if budget == 48:
                ax.text(.012, y, title, transform=transform, va="center",
                        color=INK, fontsize=8.3, weight="bold")
                if i:
                    ax.plot([.012, .988], [y-.75]*2, transform=transform,
                            clip_on=False, color=GRID, lw=.8)
            for j, (suffix, change) in enumerate(CHANGES):
                delta, low, high = data[critic + suffix, budget]
                if not -34 < low <= delta <= high < 10:
                    raise ValueError("Contrast outside the plotted range")
                if budget == 48:
                    ax.text(.143, y+j, change, transform=transform, va="center",
                            color=INK, fontsize=8.1)
                ax.plot([low, high], [y+j]*2, color=color, lw=1.4, solid_capstyle="round")
                ax.plot(delta, y+j, "o", color=color, ms=4.5, mec="white", mew=.5)
                estimate = f"{Decimal(str(delta)):+.2f}".replace("-", "−")
                ax.text(left+.324, y+j, estimate, transform=transform,
                        ha="right", va="center", color=INK, fontsize=8)
    fig.text(.012, .018, "Bars show nominal 95% bootstrap intervals, resampling 10 seeds and 36 maps.",
             fontsize=8, color=MUTED)
    save(fig, "controls_factorial")


def curves():
    data = {}
    for r in rows("validation_curves"):
        data.setdefault(r["arm"], []).append((float(r["transitions"])/1000, float(r["capture_pct"])))
    fig, axes = plt.subplots(1, 3, figsize=(6, 2.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, top=.75, bottom=.18, wspace=.08)
    for ax, (critic, (label, color)) in zip(axes, CRITICS.items()):
        style(ax, axis="y")
        ax.axvline(122.88, color=MUTED, lw=.8)
        ax.axhline(data[critic][0][1], **REF)
        for suffix, _ in CHANGES:
            x, y = zip(*data[critic+suffix])
            taught, five = "kl" in suffix, "n5" in suffix
            ax.plot(x, y, color=color if taught else INK, lw=1.7, ls="-" if five else (0, (1.2, 1.3)),
                    solid_capstyle="round", zorder=3)
        ax.set_title(label, fontsize=9, color=INK, fontweight="bold", loc="left", pad=5)
        ax.set_xticks([0, 122.88, 250, 375, 491.52], ["0", "123", "250", "375", "492"])
    axes[0].set_ylabel("Validation capture (%)", fontsize=8.5, color=INK)
    axes[1].set_xlabel("Training transitions (thousands). Vertical line: published budget", fontsize=8.5, color=INK)
    mix = MUTED
    handles = [Line2D([], [], color=INK, lw=1.7, ls=(0, (1.2, 1.3))), Line2D([], [], color=INK, lw=1.7),
               Line2D([], [], color=CRITICS["hybrid"][1], lw=1.7, ls=(0, (1.2, 1.3))),
               Line2D([], [], color=CRITICS["hybrid"][1], lw=1.7),
               Line2D([], [], color=mix, lw=REF["lw"], ls=REF["ls"])]
    fig.legend(handles, ["One step", "Five steps", "One step + teacher (panel color)", "Five steps + teacher",
                         "Frozen teacher"], loc="upper left", bbox_to_anchor=(.06, 1.02), ncol=3,
               frameon=False, fontsize=7.6, labelcolor=INK, handletextpad=.5, columnspacing=1.2, handlelength=2.4)
    save(fig, "controls_curves")


def evaders():
    """Print each capture rate so nearly identical results remain distinguishable."""
    order = ("P5", "P5eta:0.05", "P5eta:0.1", "P5eta:0.25")
    data = {(r["controller"], r["evader"]): float(r["capture_pct"])
            for r in rows("evaders") if r["split"] == "horizon12"}
    series = (("greedy", "Frozen greedy teacher"), ("nstep", "Five-step hybrid"),
              ("horizon_il", "Time + penalty + mask"), ("qr", "QR-DQN"),
              ("flow", "Grid flow"), ("base", "Original hybrid"), ("G4", "Scripted G4"))
    values = [[data[key, e] for e in order] for key, _ in series]
    fig, ax = plt.subplots(figsize=(6, 2.53))
    fig.subplots_adjust(left=.29, right=.99, top=.746, bottom=.015)
    colors = LinearSegmentedColormap.from_list("capture", ["#F6FAFB", "#99CED0", "#084D59"])
    ax.set_xlim(-.5, len(order)-.5)
    ax.set_ylim(len(series)-.5, -.5)
    ax.spines[:].set_visible(False)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(order)), ["0%", "5%", "10%", "25%"])
    ax.set_yticks(range(len(series)), [label for _, label in series])
    ax.tick_params(length=0, labelsize=8.5, labelcolor=INK, pad=5)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, facecolor=colors(v/100), edgecolor="white", lw=1))
            ax.text(j, i, f"{Decimal(str(v)):.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v >= 81 else "black")
    fig.text(.012, .935, "Capture rate (%) on the 12 benchmark maps", color=INK, fontsize=10, weight="bold")
    fig.text(.64, .852, "Probability of a random evader move", ha="center", color=MUTED, fontsize=8.5)
    save(fig, "controls_evaders")


def reliability():
    data = rows("reliability")
    panels = (("horizon_il", "Time + KL + mask"), ("nstep", "Five steps"),
              ("hybrid_n5_kl", "Five steps + KL, long run"))
    fig, axes = plt.subplots(1, 3, figsize=(6, 2.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.985, top=.78, bottom=.18, wspace=.12)
    for ax, (key, label) in zip(axes, panels):
        style(ax, axis="both")
        ax.plot([0, 100], [0, 100], **REF)
        for kind, color, face in (("raw", "#B8500F", "#B8500F"), ("recalibrated", "#3B62C4", "white")):
            rs = [r for r in data if r["controller"] == key and r["forecast"] == kind and int(r["episodes"]) >= 100]
            x, y = ([100*float(r[k]) for r in rs] for k in ("predicted", "observed"))
            ax.plot(x, y, color=color, lw=1.5, zorder=3)
            ax.scatter(x, y, s=26, facecolor=face, edgecolor=color, lw=1.3, zorder=4)
        ax.set_title(label, fontsize=8, color=INK, fontweight="bold", loc="left", pad=5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Observed capture (%)", fontsize=8.5, color=INK)
    axes[1].set_xlabel("Forecast capture probability (%)", fontsize=8.5, color=INK)
    handles = [Line2D([], [], color="#B8500F", marker="o", ms=5, lw=1.5),
               Line2D([], [], color="#3B62C4", marker="o", ms=5, mfc="white", lw=1.5),
               Line2D([], [], color=REF["color"], lw=REF["lw"], ls=REF["ls"])]
    fig.legend(handles, ["Raw forecast", "Recalibrated on validation maps", "Perfect calibration"], loc="upper left",
               bbox_to_anchor=(.07, 1.01), ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    save(fig, "controls_reliability")


def verify_inputs():
    """Check every source table before replacing any figure."""
    report.verify()
    study = report.Study()
    comparison = known_vs_new.comparison(study)
    if known_vs_new.CSV.read_text() != known_vs_new.csv_text(comparison):
        raise ValueError("Stale results/known_vs_new.csv, run python3 scripts/known_vs_new.py")
    tables = report.tables(study)
    for name in ("capture", "contrasts", "validation_curves", "evaders", "reliability"):
        path = DATA / f"{name}.csv"
        if not report.same(path.read_text(), report.text(tables[name])):
            raise ValueError(f"Stale {path.name}, check the matched study with scripts/controls_report.py --check")


def main():
    verify_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    known_new()
    factorial()
    curves()
    evaders()
    reliability()


if __name__ == "__main__":
    main()
