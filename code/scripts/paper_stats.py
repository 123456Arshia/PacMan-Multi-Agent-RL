"""Reproduce the manuscript's three paired, two-sided t tests with SciPy.

Each seed contributes one capture-rate difference on the same 2,400 starts.
The unadjusted 95% intervals and tests assume independent training seeds and
approximately normal differences conditional on the fixed layouts. The Holm
adjustment is a post hoc sensitivity check limited to the three primary
comparisons. The leave-one-map-out range summarizes point estimates only.
Neither analysis estimates uncertainty over new maps.
"""
import argparse
import csv
import io
import math
from statistics import mean, stdev

from scipy.stats import t

from check_study import verify
from horizon_report import ROOT, p2


DIRECTORY = ROOT / "results/horizon"
PRIMARY = "horizon_il"
REFERENCES = ("base", "qr", "flow")


def contrasts(tables):
    """Use integer counts regenerated from test_episodes.csv before rounding."""
    seed_wins = {(r["policy"], r["seed"]): r["captures"] for r in tables["by_seed"]}
    map_wins = {(r["policy"], r["map"]): r["captures"] for r in tables["by_map"]}
    maps = sorted({m for _, m in map_wins})
    n = len(p2.SEEDS)
    df = n - 1
    per_seed = len(maps) * p2.STARTS
    per_map = n * p2.STARTS
    rows = []
    for ref in REFERENCES:
        gaps = [seed_wins[PRIMARY, i] - seed_wins[ref, i] for i in p2.SEEDS]
        diffs = [100 * gap / per_seed for gap in gaps]
        delta, sd = mean(diffs), stdev(diffs)
        se = sd / math.sqrt(n)
        statistic = delta / se
        half_width = t.ppf(0.975, df) * se
        map_gaps = [map_wins[PRIMARY, m] - map_wins[ref, m] for m in maps]
        total = sum(gaps)
        p2.require(total == sum(map_gaps), f"Inconsistent seed and map totals for {ref}")
        leave_out = [100 * (total - gap) / ((len(maps) - 1) * per_map) for gap in map_gaps]
        rows.append(dict(
            policy=PRIMARY, reference=ref, seeds=n, df=df, delta_pp=delta, delta_sd_pp=sd,
            seed_ci95_low_pp=delta - half_width, seed_ci95_high_pp=delta + half_width,
            t_stat=statistic, p_two_sided=2 * t.sf(abs(statistic), df),
            seeds_ahead=sum(g > 0 for g in gaps), maps=len(maps),
            maps_ahead=sum(g > 0 for g in map_gaps),
            leave_one_map_out_min_pp=min(leave_out), leave_one_map_out_max_pp=max(leave_out)))

    # Holm step-down adjusted p-values must be nondecreasing in raw p-value order.
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p_two_sided"])):
        previous = max(previous, min(1.0, (len(rows) - i) * row["p_two_sided"]))
        row["p_holm_posthoc"] = previous
    return rows


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f"{x:.12f}" if key.startswith("p_") else
                         f"{x:.8f}" if key.endswith("_pp") or key == "t_stat" else x
                         for key, x in row.items()})
    return buf.getvalue().encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Compare the regenerated CSV byte for byte without writing")
    args = parser.parse_args()
    path = DIRECTORY / "paper_stats.csv"
    content = csv_bytes(contrasts(verify(DIRECTORY)))
    if args.check:
        if path.read_bytes() != content:
            parser.exit(1, "Recomputed results differ from paper_stats.csv\n")
        print("Verified results/horizon/paper_stats.csv")
    else:
        path.write_bytes(content)
        print(content.decode("utf-8"), end="")
