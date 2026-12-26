"""Score both flow policies' 16 equally weighted particles on paired P5 starts.

All particles are unshaped discounted returns and are scored without clipping.
Variance and spread average each start's population variance and SD. Coverage
uses the inclusive 10th–90th interval with linear interpolation between order
statistics. The support diagnostics separate values outside [0, 1] from values
in the gap between zero and the smallest positive return. All fractions use
units of one. Point MAE scores the same policy's particle mean on the same
outcomes, equivalent to CRPS for a point mass at that mean.
"""
import argparse
import csv
import io
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("gnn_flow", "gnn_warm_flow")
KEY = ("map", "seed", "policy", "start_id")
PARTICLES = tuple(f"z{i}" for i in range(16))
SEEDS, STARTS, HORIZON, GAMMA = 10, 200, 100, 0.99


def require(condition, message):
    if not condition:
        raise ValueError(message)


def maps():
    result = set()
    for line in (ROOT / "maps/phase2/test_set.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        path, _, opponent = line.split()
        name = Path(path).stem
        require(opponent == "P5" and name not in result, f"Invalid P5 layout {name}")
        result.add(name)
    require(len(result) == 12, "Expected 12 phase-2 test maps")
    return result


def read(path, layouts, fields, exact=False):
    with path.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        header = rows.fieldnames or []
        expected = set(KEY + fields)
        require(len(header) == len(set(header)) and expected <= set(header)
                and (not exact or set(header) == expected), f"Invalid columns in {path}")
        for row in rows:
            require(None not in row and None not in row.values(),
                    f"Malformed row in {path} at line {rows.line_num}")
            m, seed, p, start = key = row["map"], int(row["seed"]), row["policy"], int(row["start_id"])
            require(m in layouts and 0 <= seed < SEEDS and p in POLICIES and 0 <= start < STARTS,
                    f"Unexpected key {key} in {path}")
            yield key, row


def score(particles, y):
    """Score one start. Empirical CRPS includes self-pairs in the product measure."""
    z = sorted(particles)
    n = len(z)
    require(n == len(PARTICLES) and all(map(math.isfinite, z)), "Expected 16 finite particles")
    require(0 <= y <= 1, "Invalid observed return")
    mean = math.fsum(z) / n
    variance = math.fsum((v - mean)**2 for v in z) / n
    # Each sorted particle is the upper endpoint of i pairs and lower of n-1-i.
    half_pair_distance = math.fsum((2*i - n + 1)*v for i, v in enumerate(z)) / (n*n)
    crps = math.fsum(abs(v-y) for v in z) / n - half_pair_distance
    # At n=16 the two interpolated ranks (zero-based) are 1.5 and 13.5.
    low, high = (z[1]+z[2])/2, (z[13]+z[14])/2
    below, above = sum(v < 0 for v in z), sum(v > 1 for v in z)
    return dict(predicted_mean=mean, observed_mean=y, mean_variance=variance,
                mean_spread=math.sqrt(variance), empirical_crps=crps,
                point_mae=abs(mean-y), squared_error=(mean-y)**2,
                below_zero_fraction=below/n, above_one_fraction=above/n,
                outside_unit_fraction=(below+above)/n,
                positive_gap_fraction=sum(0 < v < GAMMA**(HORIZON-1) for v in z)/n,
                coverage_10_90=int(low <= y <= high), width_10_90=high-low)


def analyze(directory):
    layouts = maps()
    n = len(layouts) * SEEDS * STARTS
    outcomes = {}
    for key, row in read(directory / "test_episodes.csv", layouts, ("captured", "steps")):
        require(key not in outcomes, f"Duplicate episode {key}")
        captured, steps = int(row["captured"]), int(row["steps"])
        require(captured in (0, 1) and 1 <= steps <= HORIZON and (captured or steps == HORIZON),
                f"Invalid capture or length {key}")
        outcomes[key] = captured * GAMMA**(steps-1)
    # Unique keys restricted to the specified Cartesian product imply full coverage.
    require(len(outcomes) == n * len(POLICIES), "Incomplete episode coverage")
    scores = {p: [] for p in POLICIES}
    for key, row in read(directory / "forecasts.csv", layouts, PARTICLES, exact=True):
        require(key in outcomes, f"Duplicate or unmatched forecast {key}")
        values = [float(row[k]) for k in PARTICLES]
        scores[row["policy"]].append(score(values, outcomes.pop(key)))
    require(not outcomes, f"Missing {len(outcomes)} forecast(s)")
    result = []
    for policy, rows in scores.items():
        means = {k: math.fsum(r[k] for r in rows)/n for k in rows[0]}
        means["rmse"] = math.sqrt(means.pop("squared_error"))
        means["point_mae_minus_crps"] = means["point_mae"] - means["empirical_crps"]
        require(all(map(math.isfinite, means.values())), f"Nonfinite summary for {policy}")
        result.append(dict(policy=policy, episodes=n, **means))
    return result


def report(directory, check=False):
    rows = analyze(directory)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})
    output = directory / "forecasts_summary.csv"
    data = buf.getvalue().encode("utf-8")
    if check:
        require(output.read_bytes() == data, f"Stale summary {output}")
    else:
        tmp = output.with_suffix(".csv.tmp")
        tmp.write_bytes(data)
        tmp.replace(output)
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "results/flow")
    parser.add_argument("--check", action="store_true", help="Check the saved CSV without rewriting")
    args = parser.parse_args()
    print(report(args.dir, args.check), end="")
