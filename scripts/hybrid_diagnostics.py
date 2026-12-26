"""Post-run comparison of decision errors, training captures and a zero-return forecast."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import fmean

from hybrid_report import ROOT, POLICIES, p2, score, Z, verify_hashes, RAW, HYBRID


def analyze(folder):
    logs=[f"train/{name}_s{s}.csv" for s in p2.SEEDS for name in POLICIES]
    verify_hashes(folder/"SHA256SUMS",folder,(*RAW,*logs))
    groups=defaultdict(dict)
    with (folder/"test_episodes.csv").open() as f:
        for r in csv.DictReader(f):
            key=(r["map"],int(r["seed"]),int(r["start_id"]))
            policy=r["policy"]
            p2.require(policy in POLICIES and key not in groups[policy],"Invalid episode")
            groups[policy][key]=(int(r["first_error"] or 101),
                                 int(r["captured"])*.99**(int(r["steps"])-1))
    ref=groups[HYBRID].keys()
    p2.require(len(ref)==24000 and all(groups[pol].keys()==ref for pol in POLICIES),
               "Unpaired outcomes")
    scored=defaultdict(dict)
    with (folder/"forecasts.csv").open() as f:
        for r in csv.DictReader(f):
            key=(r["map"],int(r["seed"]),int(r["start_id"]))
            policy=r["policy"]
            p2.require(key not in scored[policy],"Duplicate forecast")
            observed=groups[policy][key][1]
            values=[float(r[c]) for c in (Z if policy==HYBRID else Z[:16])]
            scored[policy][key]=score(policy,values,observed)["crps"]
    results=[]
    for pol in POLICIES:
        p2.require(scored[pol].keys()==ref,"Missing prediction")
        training=[]
        for s in p2.SEEDS:
            with (folder/f"train/{pol}_s{s}.csv").open() as f:
                training.append([int(r["captures"]) for r in csv.DictReader(f)])
        p2.require(all(len(run)==48 for run in training),"Training incomplete")
        decisions=groups[pol].values()
        optimal={f"optimal_through_{k}_pct":100*fmean(t>k for t,_ in decisions)
                 for k in (1,5,10,20)}
        quarters={f"training_captures_q{q+1}":sum(sum(run[q*12:q*12+12]) for run in training)
                  for q in range(4)}
        # CRPS of an atom at zero is |y|, and each outcome is nonnegative.
        zero=fmean(y for _,y in decisions)
        crps=fmean(scored[pol].values())
        results.append(dict(policy=pol,**optimal,**quarters,
                            training_captures=sum(quarters.values()),
                            crps=crps,always_timeout_crps=zero,crps_gain_vs_timeout=zero-crps))
    return p2.csv_text(results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir",type=Path,default=ROOT/"results/hybrid")
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    text=analyze(args.dir)
    dest=args.dir/"diagnostics.csv"
    if args.check:
        p2.require(text==dest.read_text(),"Stale diagnostics")
    else:
        dest.write_text(text)
    print(text,end="")
