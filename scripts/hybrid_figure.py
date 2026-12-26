"""Compare performance and forecast quality from the verified hybrid archive."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D

from hybrid_report import HYBRID, QR, FLOW, POLICIES, NAMES, ROOT, report


INK="#112D42"
GRAY="#506779"
RULE="#DBE4EB"
COLORS={HYBRID:"#00796C", QR:"#4462AA", FLOW:"#BE511D"}


def style(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0,labelcolor=GRAY,labelsize=10,pad=6)
    ax.grid(axis="x",lw=.8,color=RULE)
    ax.set_axisbelow(True)


def draw(directory):
    t=report(directory,check=True)
    rates={r["policy"]:r for r in t["summary"]}
    seeds={(r["policy"],r["seed"]):r["capture_pct"] for r in t["by_seed"]}
    layouts=[r["map"] for r in t["by_map"] if r["policy"]==HYBRID]
    maps={(r["policy"],r["map"]):r["capture_pct"] for r in t["by_map"]}
    forecasts={r["policy"]:r["crps"] for r in t["forecasts_summary"]}
    scores={(r["policy"],r["seed"]):r["crps"] for r in t["forecasts_by_seed"]}
    fig=plt.figure(figsize=(13.8,7.6),facecolor="white")
    fig.text(.036,.919,"How well did the hybrid GNN pursue P5?",fontsize=22,color=INK,weight="bold")
    fig.text(.037,.862,"Three imitation-initialized critics   /   10 seeds each   /   12 fresh maps   /   200 common starts per map",
             fontsize=12,color=GRAY)
    left=fig.add_axes([.153,.552,.268,.193])
    bottom=fig.add_axes([.153,.209,.268,.193])
    right=fig.add_axes([.657,.209,.302,.536])
    fig.text(.037,.784,"A    Capture within 100 steps",fontsize=13.2,color=INK,weight="bold")
    fig.text(.037,.442,"B    Return error on each policy’s own outcomes",fontsize=13.2,color=INK,weight="bold")
    fig.text(.545,.784,"C    Hybrid capture difference by map",fontsize=13.2,color=INK,weight="bold")
    for ax,data,means,fmt in ((left,seeds,{k:r["capture_pct"] for k,r in rates.items()},".2f"),
                              (bottom,scores,forecasts,".4f")):
        style(ax)
        ax.set_yticks(range(3),[NAMES[k] for k in POLICIES],color=INK,fontsize=11)
        ax.set_ylim(2.56,-.56)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        low,high=min(data.values()),max(data.values())
        gap=max(high-low,.001)
        ax.set_xlim(max(0,low-.12*gap),high+.12*gap)
        for i,k in enumerate(POLICIES):
            c=COLORS[k]
            ax.scatter([data[k,s] for s in range(10)],[i+(s-4.5)*.05 for s in range(10)],
                       s=30,alpha=.58,color=c,lw=0,zorder=2)
            ax.scatter(means[k],i,s=76,marker="D",facecolor=c,edgecolor="white",zorder=3)
            value=format(means[k],fmt)+("%" if ax==left else "")
            ax.text(1.048,i,value,transform=ax.get_yaxis_transform(),va="center",
                    color=c,fontsize=11,weight="bold")
    left.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    style(right)
    labels=[m.replace("hybrid_","").replace("_nb_s"," W ").replace("_b_s"," B ").title()
            for m in layouts]
    right.set_yticks(range(12),labels,fontsize=10,color=INK)
    right.set_ylim(11.57,-.57)
    right.axvline(0,color=GRAY,lw=1.1)
    right.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    for y in (3.5,7.5):
        right.axhline(y,color=RULE,lw=1)
    for name,offset in ((QR,-.16),(FLOW,.16)):
        values=[maps[HYBRID,m]-maps[name,m] for m in layouts]
        ys=[i+offset for i in range(12)]
        right.hlines(ys,0,values,colors=COLORS[name],lw=2,alpha=.7)
        right.scatter(values,ys,color=COLORS[name],s=31,lw=0,zorder=2)
    right.margins(x=.07)
    fig.text(.037,.114,"Dots show training seeds. Diamonds show means.",fontsize=10.4,color=INK)
    fig.text(.037,.065,f"Higher capture and lower CRPS are better. Scripted G4 caught {rates['G4']['capture_pct']:.2f}%.",
             fontsize=10,color=GRAY)
    handles=[Line2D([],[],marker='o',lw=1.8,color=COLORS[k],label="Hybrid minus "+NAMES[k]) for k in (QR,FLOW)]
    fig.legend(handles=handles,loc="lower left",bbox_to_anchor=(.537,.093),ncols=2,fontsize=10,
               labelcolor=INK,frameon=False)
    fig.text(.545,.065,"Percentage points. B denotes bordered and W wrapping layouts.",fontsize=10,color=GRAY)
    fig.savefig(directory/"comparison.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir",type=Path,default=ROOT/"results/hybrid")
    draw(cli.parse_args().dir)
