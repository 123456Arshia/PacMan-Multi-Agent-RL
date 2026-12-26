"""Explore the hybrid first-action forecast of eventual capture and conditional timing.

Use the recorded controller's own realized outcomes. This secondary analysis
describes aggregate reliability, not calibration at a fixed state.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from hybrid_report import HYBRID, RAW, ROOT, Z, verify_hashes, p2


def summarize(rows):
    n = len(rows)
    times = [(t, k) for _, y, t, k in rows if y]
    return dict(episodes=n, captures=len(times), mean_probability=fmean(x for x, *_ in rows),
                observed_rate=len(times)/n, brier=fmean((x-y)**2 for x, y, *_ in rows),
                predicted_steps_on_wins=fmean(t for t, _ in times) if times else "",
                observed_steps_on_wins=fmean(k for _, k in times) if times else "",
                time_mae_on_wins=fmean(abs(t-k) for t, k in times) if times else "")


def analyze(folder):
    verify_hashes(folder/"SHA256SUMS",folder,RAW)
    outcomes = {}
    def key(r):
        return r["map"], int(r["seed"]), int(r["start_id"])
    with (folder/"test_episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["policy"]==HYBRID:
                p2.require(key(r) not in outcomes, "Duplicate episode")
                outcomes[key(r)] = int(r["captured"]),int(r["steps"])
    p2.require(len(outcomes)==24000, "Incomplete hybrid episodes")
    rows, groups, seeds = [], defaultdict(list), defaultdict(list)
    with (folder/"forecasts.csv").open() as f:
        for r in csv.DictReader(f):
            if r["policy"]!=HYBRID:
                continue
            y, step = outcomes.pop(key(r))
            weights = [float(r[c]) for c in Z]
            total = math.fsum(weights)
            p2.require(all(0<=v<=1 for v in weights) and abs(total-1)<1e-5,
                       "Invalid forecast probabilities")
            mass = math.fsum(weights[1:])
            p2.require(mass>0, "No conditional time distribution")
            prob = mass/total
            conditional_mean = math.fsum(k*v for k, v in enumerate(weights))/mass
            row = (prob, y, conditional_mean, step)
            rows.append(row)
            groups[min(9,int(10*prob))].append(row)
            seeds[key(r)[1]].append(row)
    p2.require(not outcomes, "Missing forecast")
    result = [dict(group="all",index="",**summarize(rows))]
    for name, selected in (("seed",seeds),("bin",groups)):
        for i in sorted(selected):
            result.append(dict(group=name,index=i,**summarize(selected[i])))
    return result


def report(folder,check=False):
    rows=analyze(folder)
    path=folder/"hybrid_calibration.csv"
    text=p2.csv_text(rows)
    if check:
        p2.require(path.read_text()==text,"Stale calibration table")
    else:
        path.write_text(text)
    return text


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,default=ROOT/"results/hybrid")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    print(report(args.dir,args.check),end="")
