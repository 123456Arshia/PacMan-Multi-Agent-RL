"""Verify and summarise the archived Python experiment using the standard library."""
import argparse
import csv
import io
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/graph_policy"
OLD = ROOT / "results/imit"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def group(rows, field):
    result = defaultdict(list)
    for row in rows:
        result[row[field]].append(row)
    return result


def reference(name, split, maps, n):
    stem = "refs" if name == "G4" else name
    rows = [r for r in read(OLD / "episodes" / f"{stem}.{split}.csv")
            if r["split"] == split and r["policy"] == name
            and r["opponent"] == "P5" and r["map"] in maps]
    require(len(rows) == len(maps) and {r["map"] for r in rows} == maps
            and all(int(r["episodes"]) == n for r in rows), f"Bad reference {name}")
    return {r["map"]: (int(r["captures"]), int(r["onpolicy_steps"])) for r in rows}


def rates(rows):
    def total(key):
        return sum(int(r[key]) for r in rows)
    return dict(captures=total("captured"), episodes=len(rows),
                capture_pct=100*total("captured")/len(rows),
                in_play_pct=100*total("optimal")/total("steps"),
                mean_steps=total("steps")/len(rows),
                revisit_pct=100*total("revisits")/total("steps"), switches=total("switches"))


def analyze(split, tables):
    n = 200 if split == "val" else 500
    maps = {r["map"] for r in read(OLD / "oracle_stats.csv") if r["split"] == split and
            (split == "val" or 100*int(r["Tp5_prot_le90_n"]) >= 99*int(r["prot_tuples"]))}
    require(len(maps) == (6 if split == "val" else 15), "Unexpected map count")
    baseline = reference("G4", split, maps, n)
    g4 = read(OUT / f"{split}_g4.csv")
    require(len(g4) == len(maps) and all(int(r["episodes"]) == n for r in g4)
            and baseline == {r["map"]: (int(r["captures"]), int(r["steps"])) for r in g4},
            f"G4 replay mismatch in {split}")
    old = {}
    for name in ("shared_ego-dist", "joint_ego-dist"):
        refs = [reference(f"{name}_s{i}", split, maps, n) for i in range(2)]
        old[name] = {m: 100*sum(ref[m][0] for ref in refs)/(2*n) for m in maps}
    starts = {}
    for m in maps:
        oracle = read(OLD / "oracle_rollouts" / f"oracle_{m}.csv")
        starts[m] = {int(r["start_id"]): int(r["T_start"]) for r in oracle if r["opponent"] == "P5"}
        require(set(starts[m]) == set(range(n)), f"Missing starts on {m}")

    fixed = read(OUT / f"{split}_fixed.csv")
    keys = {(m, str(s)) for m in maps for s in range(5)}
    require(len(fixed) == len(keys) and {(r["map"], r["seed"]) for r in fixed} == keys
            and all(0 <= int(r["optimal"]) <= int(r["states"]) == 4000 for r in fixed),
            f"Invalid fixed states in {split}")

    def accuracy(field=None, value=None):
        data = [r for r in fixed if field is None or r[field] == value]
        return 100 * sum(int(r["optimal"]) for r in data) / (4000*len(data))

    policies = group(read(OUT / f"{split}_episodes.csv"), "policy")
    require(set(policies) == ({"repeat", "greedy"} if split == "val" else {"repeat"}),
            "Unexpected policy arm")
    paired = {}
    for name, rows in policies.items():
        seen = {}
        for r in rows:
            m, s, i = r["map"], r["seed"], int(r["start_id"])
            t, win, valid, repeats, switches = (int(r[k]) for k in
                                               ("steps", "captured", "optimal", "revisits", "switches"))
            require((m, s) in keys and starts[m][i] == int(r["initial_T"]), "Unmatched start")
            require((m, s, i) not in seen and win in (0, 1) and 1 <= t <= 100 and (t == 100 or win)
                    and 0 <= valid <= t and 0 <= switches <= repeats < t and
                    (name != "greedy" or switches == 0), "Invalid or duplicate episode")
            require((valid == t and not r["first_error"] and win and t <= starts[m][i])
                    or (valid < t and 1 <= int(r["first_error"]) <= valid+1), "Error timing mismatch")
            seen[m, s, i] = win
        require(len(seen) == len(keys)*n, "Incomplete run")
        paired[name] = seen
        seed_rates = []
        for seed, sample in sorted(group(rows, "seed").items()):
            values = rates(sample)
            seed_rates.append(values["capture_pct"])
            tables["by_seed"].append(dict(split=split, policy=name, seed=seed,
                                          fixed_pct=accuracy("seed", seed), **values))
        above = ties = 0
        for m, sample in sorted(group(rows, "map").items()):
            values = rates(sample)
            g4_pct = 100*baseline[m][0]/n
            delta = values["capture_pct"] - g4_pct
            above += delta > 0
            ties += delta == 0
            tables["by_map"].append(dict(split=split, policy=name, map=m, fixed_pct=accuracy("map", m),
                                         **values, g4_pct=g4_pct, gap_pp=delta,
                                         old_shared_pct=old["shared_ego-dist"][m],
                                         old_joint_pct=old["joint_ego-dist"][m]))
        tables["summary"].append(dict(split=split, policy=name, fixed_pct=accuracy(),
                                      **rates(rows), seed_sd_pp=statistics.stdev(seed_rates),
                                      above_g4=above, tied_g4=ties, below_g4=len(maps)-above-ties,
                                      g4_pct=100*sum(v[0] for v in baseline.values())/(n*len(maps)),
                                      old_shared_pct=statistics.mean(old["shared_ego-dist"].values()),
                                      old_joint_pct=statistics.mean(old["joint_ego-dist"].values())))
    if split == "val":
        changes = [win - paired["greedy"][k] for k, win in paired["repeat"].items()]
        print(f"Validation pairs: {changes.count(1)} gained, {changes.count(-1)} lost, "
              f"{changes.count(0)} unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args()
    tables = defaultdict(list)
    for split in ("val", "test"):
        analyze(split, tables)
    for key, rows in tables.items():
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
        path = OUT / f"{key}.csv"
        if args.check:
            require(path.read_text() == buffer.getvalue(), f"Stale output: {path}")
        else:
            path.write_text(buffer.getvalue())
    for row in tables["summary"]:
        print("{split:<5} {policy:<7} {captures}/{episodes} = {capture_pct:.2f}%  "
              "seed SD {seed_sd_pp:.2f} pp  G4 {g4_pct:.2f}%".format(**row))


if __name__ == "__main__":
    main()
