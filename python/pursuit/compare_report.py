"""Check the four-method P5 comparison and paired control without running a model.

Percentages pool counts. Capture has equally many starts per seed and layout.
Dispersion is the sample SD of five seed-level rates or paired differences.
A gain against a reference is a capture on a start the reference timed out on.
"""
import argparse
import csv
import hashlib
import io
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "results/imit"
IL = ROOT / "results/graph_policy"
POLICIES = ("il", "il_greedy", "dqn", "qr", "warm_qr")
REFERENCES = ("il", "il_greedy", "dqn", "qr")
SEEDS = range(5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def verify_manifests(directory, models):
    """Require both splits to use the same weights."""
    weights = {f"models/{p}_s{s}.pt" for p in ("dqn", "qr", "warm_qr") for s in SEEDS}
    for split in ("val", "test"):
        manifest = directory / f"{split}.sha256"
        expected = weights | {f"{split}_{k}.csv" for k in ("episodes", "fixed", "g4")}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split()
            require(name in expected, f"Unexpected or duplicate file in {manifest}: {name}")
            expected.remove(name)
            path = models / Path(name).name if name in weights else directory / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"{split} mismatch: {path}")
        require(not expected, f"Incomplete manifest: {manifest}")


def training(directory):
    maps = {Path(line.split()[0]).stem for line in
            (ROOT / "maps/e3/train_maps.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")}
    require(len(maps) == 24, "Wrong training layout count")
    for seed in SEEDS:
        rows = list(read(directory / f"train_s{seed}.csv"))
        require(len(rows) == 3*48, "Incomplete training history")
        order = None
        for method in ("dqn", "qr", "warm_qr"):
            run = [r for r in rows if r["method"] == method]
            schedule = [r["map"] for r in run]
            require(len(run) == 48 and set(schedule[:24]) == set(schedule[24:]) == maps
                    and (order is None or schedule == order), "Unpaired training schedule")
            order = schedule
            transitions = updates = captures = 0
            for i, row in enumerate(run):
                t, wins = int(row["transitions"]), int(row["captures"])
                require(int(row["seed"]) == seed and int(row["batch"]) == i
                        and int(row["episodes"]) == 32 and 0 <= wins <= 32
                        and 100*(32-wins)+wins <= t <= 3200
                        and math.isfinite(float(row["mean_loss"])), "Invalid training batch")
                transitions += t
                captures += wins
                updates += int(row["updates"])
                require(updates == transitions // 64, "Incorrect update count")
            yield dict(seed=seed, policy=method, episodes=1536, captures=captures,
                       transitions=transitions, updates=updates)


def references(directory, split, n):
    maps = {r["map"] for r in read(ORIGINAL / "oracle_stats.csv") if r["split"] == split
            and (split == "val" or 100*int(r["Tp5_prot_le90_n"]) >= 99*int(r["prot_tuples"]))}
    require(len(maps) == (6 if split == "val" else 15), f"Wrong {split} layout count")
    rows = [r for r in read(ORIGINAL / "episodes" / f"refs.{split}.csv")
            if r["split"] == split and r["map"] in maps and r["policy"] == "G4"
            and r["opponent"] == "P5"]
    g4 = {r["map"]: (int(r["captures"]), int(r["onpolicy_steps"])) for r in rows}
    replay = list(read(directory / f"{split}_g4.csv"))
    require(len(rows) == len(replay) == len(maps) and set(g4) == maps
            and all(int(r["episodes"]) == n for r in rows + replay)
            and g4 == {r["map"]: (int(r["captures"]), int(r["steps"])) for r in replay},
            f"G4 capture or step count mismatch on {split}")
    times = {}
    for m in sorted(maps):
        source = read(ORIGINAL / "oracle_rollouts" / f"oracle_{m}.csv")
        starts = [r for r in source if r["opponent"] == "P5"]
        times[m] = {int(r["start_id"]): int(r["T_start"]) for r in starts}
        require(len(starts) == n and set(times[m]) == set(range(n))
                and all(r["map"] == m and r["labels"] == "p5" for r in starts),
                f"Invalid oracle reference on {m}")
    return {m: g4[m][0] for m in maps}, times


def fixed_counts(directory, split, keys):
    fixed = {}
    for r in read(directory / f"{split}_fixed.csv"):
        key = r["policy"], r["map"], int(r["seed"])
        require(key in keys and key not in fixed
                and 0 <= int(r["optimal"]) <= int(r["states"]) == 4000,
                f"Bad or duplicate fixed-state counts for {key}")
        fixed[key] = int(r["optimal"])
    require(fixed.keys() == keys, f"Missing {split} fixed-state rows")
    old = list(read(IL / f"{split}_fixed.csv"))
    expected = {(r["map"], int(r["seed"])): int(r["optimal"]) for r in old}
    for name in ("il", "il_greedy"):
        require(all(int(r["states"]) == 4000 for r in old) and len(old) == len(expected)
                and expected == {(m, s): fixed[p, m, s] for p, m, s in keys if p == name},
                f"Fixed-state IL mismatch on {split} for {name}")
    return fixed


def episode_fields(r):
    return tuple(int(r[k]) for k in ("captured", "steps", "optimal", "revisits", "switches",
                                      "initial_T")) + (r["first_error"],)


def episode_counts(directory, split, keys, n, times):
    # Retain start-level outcomes until every pair has been checked. Each policy
    # must have the complete Cartesian product of layouts, seeds and start IDs.
    cases = {key: {} for key in keys}
    for r in read(directory / f"{split}_episodes.csv"):
        name, m, seed, i = r["policy"], r["map"], int(r["seed"]), int(r["start_id"])
        key = name, m, seed
        require(key in cases and i in times[m] and i not in cases[key],
                f"Unexpected or duplicate episode {key} start {i}")
        values = episode_fields(r)
        win, t, correct, repeats, switches, initial, error = values
        require(initial == times[m][i] and win in (0, 1) and 1 <= t <= 100
                and (win or t == 100) and 0 <= correct <= t and 0 <= switches <= repeats < t
                and (name == "il" or switches == 0),
                f"Invalid episode {key} start {i}")
        require((correct == t and error == "" and win and t <= initial) or
                (correct < t and error and 1 <= int(error) <= correct+1),
                f"Inconsistent first error {key} start {i}")
        cases[key][i] = values
    require(all(len(v) == n for v in cases.values()), f"Incomplete {split} episodes")

    aliases = {"repeat": "il", "greedy": "il_greedy"} if split == "val" else {"repeat": "il"}
    checked = set()
    for r in read(IL / f"{split}_episodes.csv"):
        key = aliases[r["policy"]], r["map"], int(r["seed"])
        i = int(r["start_id"])
        require((key, i) not in checked and cases[key][i] == episode_fields(r),
                f"IL replay mismatch for {key} start {i}")
        checked.add((key, i))
    require(len(checked) == len(times)*len(SEEDS)*len(aliases)*n, f"Incomplete {split} IL archive")

    counts = {}
    for (policy, m, seed), outcomes in cases.items():
        totals = [sum(field) for field in zip(*(v[:5] for v in outcomes.values()))]
        row = dict(zip(("captures", "steps", "optimal", "revisits", "switches"), totals))
        row["all_optimal"] = sum(v[0] and v[6] == "" for v in outcomes.values())
        row["after_deviation"] = sum(v[0] and v[6] != "" for v in outcomes.values())
        require(row["all_optimal"] + row["after_deviation"] == row["captures"],
                "Incomplete capture decomposition")
        for ref in REFERENCES:
            other = cases[ref, m, seed]
            changes = [v[0] - other[i][0] for i, v in outcomes.items()]
            row[f"gained_vs_{ref}"] = changes.count(1)
            row[f"lost_vs_{ref}"] = changes.count(-1)
            row[f"gained_after_deviation_vs_{ref}"] = sum(
                v[0] and not other[i][0] and v[6] != "" for i, v in outcomes.items())
        counts[policy, m, seed] = row
    return counts


def analyze(directory, split, tables):
    n = 200 if split == "val" else 500
    g4, times = references(directory, split, n)
    maps = sorted(times)
    keys = {(p, m, s) for p in POLICIES for m in maps for s in SEEDS}
    fixed = fixed_counts(directory, split, keys)
    counts = episode_counts(directory, split, keys, n, times)

    def metrics(policy, layouts, seeds):
        selected = [(policy, m, s) for m in layouts for s in seeds]

        def total(field):
            return sum(counts[k][field] for k in selected)

        def seed_pct(name, seed):
            return 100*sum(counts[name, m, seed]["captures"] for m in layouts)/(len(layouts)*n)

        episodes = n*len(selected)
        wins, steps = total("captures"), total("steps")
        baseline = 100*sum(g4[m] for m in layouts)/(len(layouts)*n)
        result = dict(captures=wins, episodes=episodes, capture_pct=100*wins/episodes,
                      captures_all_optimal=total("all_optimal"),
                      captures_after_deviation=total("after_deviation"),
                      fixed_pct=100*sum(fixed[k] for k in selected)/(4000*len(selected)),
                      in_play_pct=100*total("optimal")/steps, mean_steps=steps/episodes,
                      revisit_pct=100*total("revisits")/steps, switches=total("switches"),
                      g4_pct=baseline, gap_pp=100*wins/episodes-baseline)
        if len(seeds) > 1:
            result["seed_sd_pp"] = statistics.stdev(seed_pct(policy, s) for s in seeds)
        for ref in REFERENCES:
            gained, lost = f"gained_vs_{ref}", f"lost_vs_{ref}"
            result[gained], result[lost] = total(gained), total(lost)
            key = f"gained_after_deviation_vs_{ref}"
            result[key] = total(key)
            result[f"delta_vs_{ref}_pp"] = 100*(result[gained]-result[lost])/episodes
            if len(seeds) > 1:
                result[f"delta_vs_{ref}_sd_pp"] = statistics.stdev(
                    seed_pct(policy, s) - seed_pct(ref, s) for s in seeds)
        return result

    for name in POLICIES:
        for seed in SEEDS:
            tables["by_seed"].append(dict(split=split, policy=name, seed=seed,
                                          **metrics(name, maps, [seed])))
        differences = []
        for m in maps:
            row = metrics(name, [m], SEEDS)
            tables["by_map"].append(dict(split=split, policy=name, map=m, **row))
            for seed in SEEDS:
                tables["by_map_seed"].append(dict(split=split, policy=name, map=m,
                                                  seed=seed, **metrics(name, [m], [seed])))
            differences.append(row["captures"] - len(SEEDS)*g4[m])
        tables["summary"].append(dict(split=split, policy=name, **metrics(name, maps, SEEDS),
                                      above_g4=sum(d > 0 for d in differences),
                                      tied_g4=differences.count(0),
                                      below_g4=sum(d < 0 for d in differences)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "results/four_way",
                        help="Folder containing both splits and receiving summary tables")
    parser.add_argument("--models", type=Path, help="Checkpoint folder for hash checks (default DIR/models)")
    parser.add_argument("--check", action="store_true", help="Verify summaries without writing")
    args = parser.parse_args()
    verify_manifests(args.dir, args.models or args.dir / "models")
    tables = defaultdict(list)
    tables["training"] = list(training(args.dir))
    for split in ("val", "test"):
        analyze(args.dir, split, tables)
    for name, rows in tables.items():
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
        path = args.dir / f"{name}.csv"
        if args.check:
            require(path.read_text(encoding="utf-8") == stream.getvalue(), f"Stale output: {path}")
        else:
            path.write_text(stream.getvalue(), encoding="utf-8")
    for r in tables["summary"]:
        print("{split:<5} {policy:<10} {captures:>5}/{episodes:<5} {capture_pct:6.2f}%  "
              "seed SD {seed_sd_pp:5.2f} pp  G4 {g4_pct:5.2f}%  "
              "vs greedy IL {delta_vs_il_greedy_pp:+6.2f} pp  vs QR {delta_vs_qr_pp:+6.2f} pp"
              .format(**r))


if __name__ == "__main__":
    main()
