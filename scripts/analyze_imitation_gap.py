"""Rebuild the P5 seed and layout comparisons from the frozen imitation archive."""
import argparse
import csv
import io
import math
import statistics
from collections import defaultdict

from check_imitation import DATA, OPPONENTS, read, require, selected_rows, test_layouts

OUT = DATA.parent / "imitation_gap"
HORIZON = 100
STARTS = 500
SEEDS = (0, 1)


def fixed_counts(model, layouts):
    rows = selected_rows(f"states/{model}.test.csv", layouts, "model", model,
                         "kind", ("trajectory", "uniform"))
    counts = defaultdict(int)
    for r in rows:
        n, valid = int(r["n"]), int(r["valid"])
        require(r["subset"] == "heldout" and n == 2000 and 0 <= valid <= n,
                f"{model} {r['map']}: bad fixed-state counts")
        counts[r["map"]] += valid
    return counts


def timeout_bounds(steps, valid, timeouts):
    """Count possible nonoptimal moves on timeouts when only totals are available."""
    failed_steps = HORIZON * timeouts
    # Assign as many valid moves as possible to timeouts for the lower bound,
    # then as many nonoptimal moves as possible for the upper bound.
    return max(0, failed_steps - valid), min(failed_steps, steps - valid)


def policy_rows(policy, seed, layouts):
    model = policy if seed is None else f"{policy}_s{seed}"
    file = "refs" if seed is None else model
    fixed = {} if seed is None else fixed_counts(model, layouts)
    rows = selected_rows(f"episodes/{file}.test.csv", layouts, "policy", model,
                         "opponent", OPPONENTS)
    for r in rows:
        if r["opponent"] != "P5":
            continue
        layout = r["map"]
        n, wins, losses = (int(r[k]) for k in ("episodes", "captures", "timeouts"))
        steps, forced, valid = (int(r["onpolicy_" + k]) for k in ("steps", "forced", "valid"))
        require(n == STARTS and 0 <= wins <= n and wins + losses == n,
                f"{model} {layout}: bad episode counts")
        # These bounds need an oracle score for every decision in every episode.
        require(0 <= valid <= forced == steps and HORIZON * losses + wins <= steps <= HORIZON * n
                and math.isclose(steps, float(r["rmst"]) * n, abs_tol=0.03),
                f"{model} {layout}: incomplete monitoring or inconsistent episode lengths")
        lo, hi = timeout_bounds(steps, valid, losses)
        yield dict(policy=policy, seed=seed, map=layout, fixed_valid=fixed.get(layout),
                   fixed_n=4000 if fixed else None, play_valid=valid, play_steps=steps,
                   captures=wins, episodes=n, timeouts=losses,
                   timeout_nonoptimal_min=lo, timeout_nonoptimal_max=hi)


def oracle_row(layout):
    rows = [r for r in read(f"oracle_rollouts/oracle_{layout}.csv") if r["opponent"] == "P5"]
    require(len(rows) == STARTS and {int(r["start_id"]) for r in rows} == set(range(STARTS)),
            f"{layout}: missing or duplicate oracle starts")
    require(all(r["map"] == layout and r["labels"] == "p5" and r["captured"] in ("0", "1")
                for r in rows), f"{layout}: bad oracle row")
    wins = sum(int(r["captured"]) for r in rows)
    return dict(policy="oracle", seed=None, map=layout, captures=wins, episodes=len(rows),
                timeouts=len(rows) - wins)


def fraction(rows, numerator, denominator):
    if rows[0].get(numerator) is None:
        return None
    total = sum(r[denominator] for r in rows)
    return sum(r[numerator] for r in rows) / total if total else None


def summarize(rows, g4):
    by_map = defaultdict(list)
    by_seed = defaultdict(list)
    for r in rows:
        by_map[r["map"]].append(r)
        if r["seed"] is not None:
            by_seed[r["seed"]].append(r)
    rates = {m: fraction(group, "captures", "episodes") for m, group in by_map.items()}
    seeds = [fraction(group, "captures", "episodes") for group in by_seed.values()]
    n_timeouts = sum(r["timeouts"] for r in rows)
    return dict(policy=rows[0]["policy"], training_seeds=len(seeds),
                fixed_rate=fraction(rows, "fixed_valid", "fixed_n"),
                play_rate=fraction(rows, "play_valid", "play_steps"),
                captures=sum(r["captures"] for r in rows), episodes=sum(r["episodes"] for r in rows),
                capture_rate=statistics.mean(rates.values()),
                seed_capture_sd=statistics.stdev(seeds) if len(seeds) > 1 else None,
                map_capture_sd=statistics.stdev(rates.values()),
                maps_above_g4=sum(rate > g4[m] for m, rate in rates.items()),
                maps_tied_g4=sum(rate == g4[m] for m, rate in rates.items()),
                maps_below_g4=sum(rate < g4[m] for m, rate in rates.items()),
                timeouts=n_timeouts,
                nonoptimal_per_timeout_min=fraction(rows, "timeout_nonoptimal_min", "timeouts"),
                nonoptimal_per_timeout_max=fraction(rows, "timeout_nonoptimal_max", "timeouts"))


def analyze():
    layouts = sorted(test_layouts())
    baseline = list(policy_rows("G4", None, set(layouts)))
    g4 = {r["map"]: r["captures"] / r["episodes"] for r in baseline}
    details, runs, totals = [], [], []
    original = {r["config"]: r for r in read("summary.csv")}
    for head in ("shared", "joint"):
        for obs in ("plain", "ego", "ego-dist"):
            policy = f"{head}_{obs}"
            combined = []
            for seed in SEEDS:
                rows = list(policy_rows(policy, seed, set(layouts)))
                result = summarize(rows, g4)
                # Report the actual per-seed rate. Dispersion needs multiple seeds.
                runs.append(dict(policy=policy, seed=seed, **{
                    k: result[k] for k in ("fixed_rate", "play_rate", "captures", "episodes",
                                           "capture_rate", "map_capture_sd")}))
                combined.extend(rows)
            result = summarize(combined, g4)
            for key, field in (("fixed_rate", "unseen_valid"), ("capture_rate", "unseen_catch_p5")):
                require(math.isclose(result[key], float(original[policy][field]), abs_tol=1e-10),
                        f"{policy}: {key} differs from the archived summary")
            details.extend(combined)
            totals.append(result)
    for rows in (baseline, [oracle_row(m) for m in layouts]):
        details.extend(rows)
        totals.append(summarize(rows, g4))
    for r in details:
        r["fixed_rate"] = fraction([r], "fixed_valid", "fixed_n")
        r["play_rate"] = fraction([r], "play_valid", "play_steps")
        r["capture_rate"] = r["captures"] / r["episodes"]
        r["capture_minus_g4"] = r["capture_rate"] - g4[r["map"]]
    return {"by_map.csv": details, "by_seed.csv": runs, "summary.csv": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify derived CSVs without writing")
    args = parser.parse_args()
    tables = analyze()
    for filename, rows in tables.items():
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10f}" if isinstance(v, float) else v for k, v in row.items()})
        path = OUT / filename
        if args.check:
            require(path.read_text(encoding="utf-8") == stream.getvalue(), f"Stale table: {path}")
        else:
            OUT.mkdir(exist_ok=True)
            path.write_text(stream.getvalue(), encoding="utf-8")
    print("15 test maps · selected checkpoints · P5 · 100 steps")
    print(f"{'Policy':<18}{'Fixed':>10}{'In play':>10}{'Capture':>10}{'Maps above/tied/below G4':>28}")
    for row in tables["summary.csv"]:
        def rate(key):
            return "—" if row[key] is None else f"{row[key]:.2%}"
        comparison = " / ".join(str(row[f"maps_{k}_g4"]) for k in ("above", "tied", "below"))
        print(f"{row['policy']:<18}{rate('fixed_rate'):>10}{rate('play_rate'):>10}"
              f"{rate('capture_rate'):>10}{comparison:>28}")


if __name__ == "__main__":
    main()
