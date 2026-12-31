"""Describe first deviations, capture times and exploration from the raw evidence."""
import argparse
import csv
import math
from statistics import fmean, stdev
from collections import Counter, defaultdict
from pathlib import Path

from horizon_report import POLICIES, ROOT, T_975_DF9, verify_hashes, p2


def diagnostics(folder):
    logs = [f"train/{k}_s{s}.csv" for k in POLICIES for s in p2.SEEDS]
    verify_hashes(folder / "SHA256SUMS", folder, ("test_episodes.csv", *logs))
    counts = defaultdict(Counter)
    seen = set()
    with (folder / "test_episodes.csv").open() as f:
        for row in csv.DictReader(f):
            k, s = row["policy"], int(row["seed"])
            key = k, s, row["map"], int(row["start_id"])
            p2.require(k in POLICIES and s in p2.SEEDS and key not in seen, "Bad episode key")
            seen.add(key)
            win, steps = int(row["captured"]), int(row["steps"])
            error = int(row["first_error"] or 101)
            p2.require(1 <= steps <= 100 and (error == 101 or 1 <= error <= steps)
                       and win in (0, 1) and (win or steps == 100), "Bad decision trace")
            v = counts[k, s]
            v["episodes"] += 1
            v["wins"] += win
            v["win_steps"] += steps * win
            v["after_error"] += win * (error <= 100)
            v["errors"] += error <= 100
            v["slow_wins"] += win * (steps > 75)
            v["revisit"] += int(row["revisits"]) > 0
            for t in (1, 5, 10, 20):
                v[t] += error > t

    for (k, s), v in counts.items():
        with (folder / f"train/{k}_s{s}.csv").open() as f:
            rows = list(csv.DictReader(f))
        p2.require(v["episodes"] == 2400 and len(rows) == 48, "Incorrect budget")
        for i, row in enumerate(rows):
            v[f"q{i//12 + 1}"] += int(row["captures"])

    def summary(k, seeds):
        v = sum((counts[k, s] for s in seeds), Counter())
        n = v["episodes"]
        p2.require(n == 2400*len(seeds), "Missing cases")
        stats = {f"optimal_through_{t}_pct": 100*v[t]/n for t in (1, 5, 10, 20)}
        return dict(policy=k, episodes=n, **stats, episodes_with_error=v["errors"],
                    wins_after_error=v["after_error"],
                    win_pct_given_error=100*v["after_error"]/v["errors"] if v["errors"] else "",
                    wins=v["wins"], wins_after_step_75=v["slow_wins"],
                    win_steps_mean=v["win_steps"]/v["wins"] if v["wins"] else "",
                    episodes_revisiting_pct=100*v["revisit"]/n,
                    training_captures=sum(v[f"q{i}"] for i in range(1, 5)),
                    **{f"training_captures_q{i}": v[f"q{i}"] for i in range(1, 5)})

    # Explicitly separate comparisons chosen after seeing the primary results.
    contrasts = []
    for a, b in (("horizon_il", "imitate"), ("horizon_il", "nstep"), ("nstep", "imitate")):
        gaps = [100*(counts[a,s]["wins"] - counts[b,s]["wins"])/2400 for s in p2.SEEDS]
        margin = T_975_DF9*stdev(gaps)/math.sqrt(len(gaps))
        delta = fmean(gaps)
        contrasts.append(dict(policy=a, reference=b, delta_pp=delta, low_pp=delta-margin,
                              high_pp=delta+margin, seeds_ahead=sum(x>0 for x in gaps),
                              seeds_tied=gaps.count(0)))
    return {"posthoc": contrasts, "diagnostics": [summary(k, p2.SEEDS) for k in POLICIES],
            "diagnostics_by_seed": [dict(seed=s, **summary(k, [s]))
                                    for k in POLICIES for s in p2.SEEDS]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/horizon")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for name, records in diagnostics(args.dir).items():
        target = args.dir / (name + ".csv")
        content = p2.csv_text(records).encode()
        if args.check:
            p2.require(target.read_bytes() == content, f"Stale diagnostics in {target}")
        else:
            target.write_bytes(content)
        print(target, len(records), "rows")
