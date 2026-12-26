"""Plot matched ten-seed capture rates and paired contrasts on the horizon split."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

from horizon_report import ROOT, NAMES, POLICIES

NAVY, GREY, RULE = "#152E43", "#506779", "#D9E3EB"
GREEN, BLUE, ORANGE, SLATE = "#007364", "#335EA8", "#B04E16", "#506D85"
PRIMARY = "horizon_il"
LABELS = dict(NAMES, clock="Remaining time", mask="Feasible times", priority="Prioritized replay",
              imitate="Teacher KL", calibrate="Brier loss", clock_il="Time + teacher KL",
              horizon_il="Time + KL + mask", full="All six changes")


def color(k):
    return {PRIMARY: GREEN, "qr": BLUE, "flow": ORANGE, "base": NAVY}.get(k, SLATE)


def table(folder, name):
    with (folder / (name + ".csv")).open() as src:
        return list(csv.DictReader(src))


def axis(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=GREY, labelsize=10, pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
    ax.grid(axis="x", color=RULE, linewidth=.7)


def comparison(folder):
    summary = {r["policy"]: float(r["capture_pct"]) for r in table(folder, "summary")}
    seeds = {(r["policy"],int(r["seed"])): float(r["capture_pct"])
             for r in table(folder,"by_seed")}
    paired = {}
    for r in table(folder, "paired"):
        k, ref = r["policy"], r["reference"]
        val, low, high = (float(r[x]) for x in ("delta_pp","seed_ci95_low_pp","seed_ci95_high_pp"))
        if ref == "base":
            paired[k] = val, low, high
        elif k == "base":
            paired[ref] = -val, -high, -low
    assert set(paired) == set(POLICIES) - {"base"}
    fig = plt.figure(figsize=(13.3,8.35),facecolor="white")
    fig.text(.035,.932,"Which changes help the pursuers capture P5?",color=NAVY,size=21,weight="bold")
    fig.text(.036,.884,"10 training seeds per method   /   12 held-out layouts   /   200 starts per layout   /   100 moves",
             color=GREY,size=12)
    left, right = [fig.add_axes(rect) for rect in ([.219,.177,.276,.602],[.633,.177,.275,.602])]
    fig.text(.036,.815,"A    Capture rate",color=NAVY,size=13.5,weight="bold")
    fig.text(.633,.815,"B    Change from original hybrid (pp)",color=NAVY,size=13.5,weight="bold")
    positions = [0,1.4,2.4,3.4,4.4,5.4,6.4,7.8,8.8,9.8,11.2,12.2]
    for ax in left, right:
        axis(ax)
        ax.set_ylim(12.85,-.65)
        ax.set_yticks([])
        for y in (.7,7.1,10.5):
            ax.axhline(y,color=RULE,lw=.95)
    left.set_xlim(0,min(100,max(max(seeds.values()),summary["G4"])*1.07))
    left.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    left.axvline(summary["G4"],color=GREY,lw=1.1,ls="--")
    right.axvline(0,color=NAVY,lw=1.25)
    vals = [0.] + [x for t in paired.values() for x in t]
    pad = .06*(max(vals)-min(vals))
    right.set_xlim(min(vals)-pad,max(vals)+pad)
    for k, y in zip(POLICIES,positions):
        ink = color(k)
        wt = "bold" if k in (PRIMARY,"base","qr","flow") else "normal"
        left.text(-.664,y,LABELS[k],transform=left.get_yaxis_transform(),va="center",
                  fontsize=11.5,color=ink if wt=="bold" else NAVY,weight=wt)
        left.scatter([seeds[k,i] for i in range(10)],[y+(i-4.5)*.061 for i in range(10)],
                     color=ink,s=25,alpha=.54,lw=0,zorder=3)
        left.scatter(summary[k],y,s=68,marker="D",edgecolor="white",color=ink,zorder=4)
        left.text(1.044,y,f"{summary[k]:.2f}%",va="center",color=ink,size=11.3,
                  transform=left.get_yaxis_transform(),weight="bold")
        if k=="base":
            right.text(.68,y,"Reference",va="center",ha="center",color=GREY,
                       transform=right.get_yaxis_transform(),size=10.5)
            continue
        v, low, high = paired[k]
        assert abs(summary[k]-summary["base"]-v)<.00001
        right.plot([low,high],[y,y],c=ink,lw=2.4,solid_capstyle="round")
        right.scatter(v,y,c=ink,s=48,zorder=3,edgecolor="white",lw=.7)
        right.text(1.045,y,f"{v:+.2f}",va="center",weight=wt,fontsize=11.3,
                   transform=right.get_yaxis_transform(),color=ink)
    fig.text(.036,.078,f"Dots at left show individual seeds. Diamonds show means. The dashed line is scripted G4 at {summary['G4']:.2f}%.",
             size=10.6,color=GREY)
    fig.text(.036,.043,"Intervals at right use ten paired seed differences (95% Student t), conditional on these maps. No adjustment for multiple comparisons.",
             color=GREY,size=10.6)
    fig.savefig(folder / "comparison.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir",type=Path,default=ROOT / "results/horizon")
    comparison(cli.parse_args().dir)
