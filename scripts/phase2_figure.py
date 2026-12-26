"""Draw the phase 2 rates from verified tables. Requires Matplotlib 3.7+."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"python"))
from pursuit.phase2_report import report

INK = "#102f43"
MUTED = "#466072"
MLP = "#376798"
GNN = "#007266"
G4 = "#b54d18"
PALETTE = [MLP, GNN]
LABELS = {"il":"Imitation", "dqn":"Double DQN", "warm_dqn":"IL → Double DQN",
          "qr":"QR-DQN", "warm_qr":"IL → QR-DQN"}


def draw(folder):
    data = report(folder, check=True)
    rates = {r["policy"]: r for r in data["summary"]}
    individual = {(r["policy"],r["seed"]): r["capture_pct"] for r in data["by_seed"]}
    ref = rates["il"]["g4_pct"]
    hi = min(100, 10*(int(max(max(individual.values()),ref)//10)+1))
    fig, ax = plt.subplots(figsize=(11.4,7.0))
    fig.subplots_adjust(left=.215,right=.775,top=.765,bottom=.146)
    fig.text(.026,.922,"Captures on twelve new pursuit layouts",fontsize=20,weight="bold",color=INK)
    fig.text(.027,.863,"Each dot is one training seed across 2,400 matched starts. Diamonds show ten-seed means.",
             color=MUTED,fontsize=11)
    ax.set_xlim(-hi*.022,hi)
    ax.set_ylim(4.64,-.63)
    ax.set_yticks(range(5),LABELS.values(),fontsize=12,color=INK)
    for y in np.arange(.5,4.5):
        ax.axhline(y,color="#e0e8ed",lw=1)
    ax.set_xticks(np.arange(0,hi+1,10 if hi>30 else 5))
    ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.tick_params(axis="x",length=0,pad=8,labelcolor=MUTED,labelsize=10)
    ax.tick_params(axis="y",length=0,pad=14)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(axis="x",linewidth=.7,color="#e0e8ed")
    ax.set_axisbelow(True)
    ax.axvline(ref,color=G4,lw=1.3,ls="--")
    for x,s in [(1.117,"Capture"),(1.31,"Seed SD")]:
        ax.text(x,1.032,s,fontsize=10,weight="bold",ha="right",transform=ax.transAxes,color=MUTED)
    for i,method in enumerate(LABELS):
        for j,prefix in enumerate(("", "gnn_")):
            c = PALETTE[j]
            name=prefix+method
            y=i+(-.19 if j==0 else .19)
            values=[individual[name,k] for k in range(10)]
            ax.scatter(values,y+np.linspace(-.116,.116,10),c=c,alpha=.65,s=28,
                       linewidths=0,zorder=2)
            avg=rates[name]["capture_pct"]
            ax.scatter(avg,y,marker="D",s=55,c=c,edgecolors="white",linewidths=1,zorder=3)
            ax.text(1.117,y,f"{avg:.2f}%",color=c,weight="bold",ha="right",va="center",
                    fontsize=11,transform=ax.get_yaxis_transform())
            ax.text(1.31,y,f"{rates[name]['seed_sd_pp']:.2f} pp",color=MUTED,ha="right",va="center",
                    fontsize=10.5,transform=ax.get_yaxis_transform())
    legend=[Line2D([],[],marker="o",lw=0,color=c,label=k) for c,k in
            zip(PALETTE,("Feature MLP","Joint-action GNN"))]
    legend.append(Line2D([],[],color=G4,ls="--",lw=1.3,label=f"Scripted G4 ({ref:.2f}%)"))
    fig.legend(handles=legend,loc="upper left",bbox_to_anchor=(.017,.85),ncols=3,frameon=False,
               fontsize=10,labelcolor=INK)
    fig.text(.026,.032,"IL = imitation learning. Seed SD is the sample standard deviation in percentage points. The time limit is 100 steps.",
             color=MUTED,size=10)
    fig.savefig(folder/"capture.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=ROOT/"results/phase2")
    draw(parser.parse_args().dir)
