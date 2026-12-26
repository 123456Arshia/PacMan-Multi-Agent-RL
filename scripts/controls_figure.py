"""Draw the matched-controls figures from the committed tables.

Run python3 scripts/controls_figure.py after controls_report.py. Writes vector PDFs
and 360 dpi PNGs to paper/figures. Critic colors pass an all-pairs color-vision check
on white. The teacher penalty and the target span are also encoded by marker and line
style, so no comparison relies on color alone.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controls"
OUT = ROOT / "paper/figures"
INK, MUTED, GRID = "#172E43", "#50697D", "#DDE5EA"
CRITICS = {"hybrid": ("Hybrid", "#00856B"), "qr": ("QR-DQN", "#3B62C4"), "flow": ("Flow matching", "#B8500F")}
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


def factorial():
    """Every critic with every intervention, at both training budgets, on the new maps."""
    data = {(r["controller"], int(r["budget"])): float(r["capture_pct"])
            for r in rows("capture") if r["split"] == "new36"}
    teacher = data["greedy", 0]
    fig, axes = plt.subplots(1, 3, figsize=(6, 2.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.175, right=.985, top=.76, bottom=.19, wspace=.1)
    if not all(30 < v < 66 for (k, _), v in data.items() if k != "G4"):
        raise ValueError("A capture rate falls outside the axis")
    for ax, (critic, (label, color)) in zip(axes, CRITICS.items()):
        style(ax)
        ax.axvline(teacher, **REF)
        for y, (suffix, _) in enumerate(CHANGES):
            a, b = data[critic+suffix, 48], data[critic+suffix, 192]
            ax.plot([a, b], [y, y], color=color, lw=1.6, alpha=.45, solid_capstyle="round", zorder=2)
            ax.scatter(a, y, s=34, facecolor="white", edgecolor=color, lw=1.5, zorder=3)
            ax.scatter(b, y, s=38, color=color, edgecolor="white", lw=.9, zorder=4)
        ax.set_title(label, fontsize=9, color=INK, fontweight="bold", loc="left", pad=5)
        ax.set_yticks(range(4), [n for _, n in CHANGES])
        ax.set_ylim(3.6, -.6)
        ax.set_xlim(30, 66)
        ax.set_xticks([30, 40, 50, 60])
    axes[1].set_xlabel("Capture rate on 36 new maps (%)", fontsize=8.5, color=INK)
    handles = [Line2D([], [], marker="o", ls="", ms=5.8, mfc="white", mec=INK, mew=1.4),
               Line2D([], [], marker="o", ls="", ms=6, mfc=INK, mec="white"),
               Line2D([], [], color=REF["color"], lw=REF["lw"], ls=REF["ls"])]
    fig.legend(handles, ["Published budget", "Four times the budget", f"Frozen teacher, no RL ({teacher:.1f}%)"],
               loc="upper left", bbox_to_anchor=(0, 1.01), ncol=3, frameon=False, fontsize=8,
               labelcolor=INK, handletextpad=.5, columnspacing=1.6)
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
    """Capture as P5 errs more often. Archived models on their original test maps."""
    order = ("P5", "P5eta:0.05", "P5eta:0.1", "P5eta:0.25")
    data = {(r["controller"], r["evader"]): float(r["capture_pct"])
            for r in rows("evaders") if r["split"] == "horizon12"}
    series = (("greedy", "Frozen teacher", MUTED, "-"), ("horizon_il", "Time + KL + mask", "#00856B", "-"),
              ("nstep", "Five-step hybrid", "#00856B", (0, (1.2, 1.3))), ("qr", "QR-DQN", "#3B62C4", "-"),
              ("flow", "Flow matching", "#B8500F", "-"), ("base", "Original hybrid", INK, (0, (1.2, 1.3))),
              ("G4", "Scripted G4", INK, "-"))
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.subplots_adjust(left=.085, right=.69, top=.96, bottom=.155)
    style(ax, "Chance that P5 plays a random move (%)", "Capture rate (%)", axis="y")
    x = [0, 5, 10, 25]
    for key, _, color, ls in series:
        y = [data[key, e] for e in order]
        ax.plot(x, y, color=color, ls=ls, lw=1.9, zorder=3)
        ax.scatter(x, y, s=24, color=color, edgecolor="white", lw=.8, zorder=4)
    ax.set_xticks(x)
    ax.set_ylim(0, 102)
    ends = sorted(((data[k, order[-1]], n, c, ls) for k, n, c, ls in series), reverse=True)
    ys = []
    for value, *_ in ends:
        ys.append(min(value, ys[-1]-6.2) if ys else value)
    for y, (value, name, color, ls) in zip(ys, ends):
        ax.plot([25.4, 26.3, 27.5], [value, y, y], color=color, lw=1.2, ls=ls, clip_on=False)
        ax.text(27.9, y, f"{name}  {value:.1f}", va="center", fontsize=8, color=INK, clip_on=False)
    ax.set_xlim(-.6, 25.4)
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


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    factorial()
    curves()
    evaders()
    reliability()
