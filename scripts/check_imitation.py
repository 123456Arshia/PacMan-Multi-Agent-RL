"""Recompute the README results from the committed evaluation CSVs, without training."""

import csv
import math
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "imit"
OPPONENTS = ("P1", "P3", "P5")


def read(path):
    with (DATA / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def test_layouts():
    # The imitation protocol uses integer counts, before rounding to percentages.
    rows = [r for r in read("oracle_stats.csv") if r["split"] == "test"]
    layouts = {r["map"] for r in rows
               if 100 * int(r["Tp5_prot_le90_n"]) >= 99 * int(r["prot_tuples"])}
    require(len(rows) == len({r["map"] for r in rows}) == 18 and len(layouts) == 15,
            "Expected 15 qualifying layouts among 18 test layouts")
    return layouts


def selected_rows(path, layouts, id_column, model, group_column, groups):
    # Episode files also include @last. Use only the validation-selected checkpoint.
    rows = [r for r in read(path) if r["split"] == "test" and r["map"] in layouts
            and r[id_column] == model]
    expected = {(layout, group) for layout in layouts for group in groups}
    actual = {(r["map"], r[group_column]) for r in rows}
    require(actual == expected and len(rows) == len(expected),
            f"{path}: missing, duplicate or unexpected evaluation rows")
    return rows


def evaluate(config, layouts):
    valid = total = 0
    captured = dict.fromkeys(OPPONENTS, 0)
    episodes = dict.fromkeys(OPPONENTS, 0)
    for seed in (0, 1):
        model = f"{config}_s{seed}"
        for r in selected_rows(f"states/{model}.test.csv", layouts, "model", model,
                               "kind", ("trajectory", "uniform")):
            n, hits = int(r["n"]), int(r["valid"])
            require(n == 2000 and 0 <= hits <= n, f"{model}: invalid state counts")
            valid += hits
            total += n
        for r in selected_rows(f"episodes/{model}.test.csv", layouts, "policy", model,
                               "opponent", OPPONENTS):
            n, hits = int(r["episodes"]), int(r["captures"])
            require(n == 500 and 0 <= hits <= n and hits + int(r["timeouts"]) == n,
                    f"{model}: invalid episode counts")
            captured[r["opponent"]] += hits
            episodes[r["opponent"]] += n
    return [(valid, total)] + [(captured[opp], episodes[opp]) for opp in OPPONENTS]


def main():
    layouts = test_layouts()
    summary = {r["config"]: r for r in read("summary.csv")}
    print(f"{len(layouts)} test layouts, training seeds 0 and 1, validation-selected checkpoints")
    print(f"{'Configuration':<19} {'Optimal action':>14} {'P1 capture':>12} "
          f"{'P3 capture':>12} {'P5 capture':>12}")
    shared_counts = None
    for config in ("shared_plain", "shared_ego", "shared_ego-dist", "joint_ego-dist"):
        counts = evaluate(config, layouts)
        rates = [hits / n for hits, n in counts]
        for field, rate in (("unseen_valid", rates[0]), ("unseen_catch_p5", rates[-1])):
            require(math.isclose(float(summary[config][field]), rate, abs_tol=1e-10),
                    f"{config}: {field} disagrees with summary.csv")
        print(f"{config:<19} {rates[0]:>14.1%} " + " ".join(f"{r:>12.1%}" for r in rates[1:]))
        if config == "shared_ego-dist":
            shared_counts = counts
    print("\nSelected configuration (shared_ego-dist)")
    for label, (hits, n) in zip(("Optimal action", *OPPONENTS), shared_counts):
        print(f"  {label:<15} {hits:>6,} / {n:>7,}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, csv.Error) as error:
        sys.exit(f"Imitation check failed: {error}")
