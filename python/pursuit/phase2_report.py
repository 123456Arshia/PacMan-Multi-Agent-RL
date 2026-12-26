"""Verify the complete ten-seed P5 benchmark and summarize paired outcomes.

Run from the repository root with python3 python/pursuit/phase2_report.py --dir
runs/phase2. Add --check to compare the report and tables without writing files.
"""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path
from statistics import stdev
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(10))
STARTS = 200
METHODS = ("il", "dqn", "warm_dqn", "qr", "warm_qr")
POLICIES = METHODS + tuple("gnn_" + p for p in METHODS)
PAIRS = [("architecture", "gnn_" + p, p) for p in METHODS]
for prefix in ("", "gnn_"):
    for scalar, quantile in (("dqn", "qr"), ("warm_dqn", "warm_qr")):
        PAIRS.append(("return", prefix + quantile, prefix + scalar))
    for method in ("dqn", "qr"):
        PAIRS.append(("initialization", prefix + "warm_" + method, prefix + method))
        PAIRS.append(("fine_tuning", prefix + "warm_" + method, prefix + "il"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        header = rows.fieldnames or []
        require(set(fields.split()) <= set(header) and len(header) == len(set(header)),
                f"Missing or duplicate column in {path}")
        for row in rows:
            require(None not in row and None not in row.values(),
                    f"Missing or extra cells in {path} at line {rows.line_num}")
            yield row


def references(folder):
    """Use independently generated oracle rollouts to verify every initial state time."""
    maps, times = [], {}
    for line in (folder / "test_set.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        maze, _, policy = line.split()
        name = Path(maze).stem
        require(policy == "P5" and name not in maps, f"Bad map or opponent on {name}")
        maps.append(name)
        src = folder / "oracle" / f"{name}.csv"
        for row in read(src, "map labels opponent start_id T_start"):
            i, initial = int(row["start_id"]), int(row["T_start"])
            require(row["map"] == name and row["labels"] == "p5" and row["opponent"] == "P5"
                    and 0 <= i < STARTS and (name, i) not in times and 1 <= initial <= 100,
                    f"Invalid oracle reference for {name}, start {i}")
            times[name, i] = initial
    require(len(maps) == 12 and len(times) == 12 * STARTS, "Incomplete phase 2 map or oracle set")
    return maps, times


class Episode(NamedTuple):
    win: int
    steps: int
    optimal: int
    revisits: int
    switches: int


def episodes(directory, maps, seeds, policies, starts, times):
    cases = {(p, m, s): {} for p in policies for m in maps for s in seeds}
    fields = "map seed policy start_id captured steps optimal initial_T first_error revisits switches"
    for r in read(directory / "test_episodes.csv", fields):
        policy, m, seed = key = r["policy"], r["map"], int(r["seed"])
        i, initial = int(r["start_id"]), int(r["initial_T"])
        require(key in cases and 0 <= i < starts and i not in cases[key],
                f"Unexpected or duplicate episode {key}, start {i}")
        e = Episode(*(int(r[k]) for k in ("captured", "steps", "optimal", "revisits", "switches")))
        require(0 < initial < 65535 and initial == times.setdefault((m, i), initial)
                and e.win in (0, 1) and 1 <= e.steps <= 100 and (e.win or e.steps == 100)
                and 0 <= e.optimal <= e.steps and 0 <= e.switches <= e.revisits < e.steps
                and (policy in ("il", "gnn_il") or e.switches == 0),
                f"Inconsistent episode {key}, start {i}")
        err = r["first_error"]
        if e.optimal == e.steps:
            # Each optimal move reduces the worst-case remaining time by at least one.
            require(err == "" and (e.steps <= initial if e.win else e.steps < initial),
                    f"Impossible all-optimal episode {key}, start {i}")
        else:
            require(err and 1 <= int(err) <= e.optimal + 1,
                    f"Invalid first deviation {key}, start {i}")
        cases[key][i] = e
    for key, rows in cases.items():
        require(len(rows) == starts, f"Incomplete episodes {key}: {len(rows)}/{starts} starts")
    return cases


def baseline(directory, maps, starts):
    wins = {}
    for row in read(directory / "test_g4.csv", "map captures episodes steps"):
        m, n, w, t = row["map"], int(row["episodes"]), int(row["captures"]), int(row["steps"])
        require(m in maps and m not in wins and n == starts and 0 <= w <= n
                and 100 * (n-w) + w <= t <= 100*n, f"Invalid G4 replay on {m}")
        wins[m] = w
    require(set(wins) == set(maps), "Incomplete G4 replay")
    return wins


def metrics(cases, g4, policy, maps, seeds, starts):
    n = starts * len(maps)
    by_seed = [sum(e.win for m in maps for e in cases[policy, m, seed].values()) for seed in seeds]
    rows = [e for s in seeds for m in maps for e in cases[policy, m, s].values()]
    wins, steps = sum(by_seed), sum(e.steps for e in rows)
    after = sum(e.win and e.optimal < e.steps for e in rows)
    baseline_pct = 100 * sum(g4[m] for m in maps) / n
    result = dict(captures=wins, episodes=len(rows), capture_pct=100*wins/len(rows),
                  g4_pct=baseline_pct, gap_pp=100*wins/len(rows)-baseline_pct,
                  steps=steps, mean_steps=steps/len(rows),
                  in_play_pct=100*sum(e.optimal for e in rows)/steps,
                  captures_all_optimal=wins-after, captures_after_deviation=after,
                  revisit_pct=100*sum(e.revisits for e in rows)/steps,
                  switches=sum(e.switches for e in rows))
    if len(seeds) > 1:
        result["seed_sd_pp"] = 100 * stdev(by_seed) / n
    return result


def paired(cases, maps, seeds, starts, factor, policy, reference, tables):
    meta = dict(factor=factor, policy=policy, reference=reference)
    n = starts * len(maps)
    changes = []
    gained = lost = after = 0
    for seed in seeds:
        plus = minus = deviations = 0
        for m in maps:
            other = cases[reference, m, seed]
            for i, e in cases[policy, m, seed].items():
                if e.win > other[i].win:
                    plus += 1
                    deviations += e.optimal < e.steps
                elif e.win < other[i].win:
                    minus += 1
        changes.append(plus-minus)
        tables["paired_by_seed"].append(dict(**meta, seed=seed, episodes=n, gained=plus,
                                             lost=minus, gained_after_deviation=deviations,
                                             delta_pp=100*(plus-minus)/n))
        gained += plus
        lost += minus
        after += deviations
    total = n * len(seeds)
    tables["paired"].append(dict(**meta, episodes=total, gained=gained, lost=lost,
                                 gained_after_deviation=after, delta_pp=100*sum(changes)/total,
                                 delta_sd_pp=100*stdev(changes)/n if len(seeds) > 1 else "",
                                 seeds_ahead=sum(x > 0 for x in changes),
                                 seeds_tied=changes.count(0), seeds_behind=sum(x < 0 for x in changes)))


def analyze(directory, maps, seeds=SEEDS, policies=POLICIES, starts=STARTS, times=None):
    """Return in-memory tables. Explicit subsets are for unit tests and smoke fixtures."""
    maps, seeds, policies = tuple(maps), tuple(seeds), tuple(policies)
    require(all(x and len(set(x)) == len(x) for x in (maps, seeds, policies))
            and starts > 0 and set(policies) <= set(POLICIES), "Invalid study dimensions")
    g4 = baseline(directory, maps, starts)
    cases = episodes(directory, maps, seeds, policies, starts, dict(times or {}))
    tables = defaultdict(list)
    for p in policies:
        tables["summary"].append(dict(policy=p, **metrics(cases, g4, p, maps, seeds, starts)))
        for s in seeds:
            tables["by_seed"].append(dict(policy=p, seed=s, **metrics(cases, g4, p, maps, [s], starts)))
        for m in maps:
            tables["by_map"].append(dict(policy=p, map=m, **metrics(cases, g4, p, [m], seeds, starts)))
            for s in seeds:
                tables["by_map_seed"].append(dict(policy=p, map=m, seed=s,
                                                  **metrics(cases, g4, p, [m], [s], starts)))
    for factor, p, ref in PAIRS:
        if p in policies and ref in policies:
            paired(cases, maps, seeds, starts, factor, p, ref, tables)
    return tables


def markdown(tables):
    rows = tables["summary"]
    best = max(rows, key=lambda r: r["captures"])
    primary = {r["reference"]: r for r in tables["paired"] if r["policy"] == "gnn_warm_qr"}
    lines = [
        "# Two-agent pursuit against P5 on new maps", "",
        f"The highest mean capture rate was **{best['capture_pct']:.2f}%** "
        f"({best['captures']:,} / {best['episodes']:,} with `{best['policy']}`). "
        f"Scripted G4 achieved {best['g4_pct']:.2f}%.", "",
        "Every training seed faced the same 200 starts on each of 12 layouts with a 100-step limit. "
        "Sample SD measures variation across ten training seeds on this fixed set of 2,400 starts.", "",
        "| Policy | Capture | Seed SD (pp) | vs G4 (pp) | Optimal in play | Wins after deviation |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append("| `{policy}` | {capture_pct:.2f}% | {seed_sd_pp:.2f} | {gap_pp:+.2f} "
                     "| {in_play_pct:.2f}% | {captures_after_deviation:,} |".format(**r))
    lines += [
        "", "The `gnn_` prefix denotes message passing over joint actions. "
        "IL uses imitation with a repeat penalty. DQN uses scalar Double DQN and QR estimates "
        "return quantiles. The `warm_` variants start from imitation weights. "
        "In-play optimality pools all decisions against the P5 oracle. A deviation is any move "
        "outside its optimal set. Counts of wins with a deviation are descriptive because "
        "different policies visit different states.", "",
        "## Main comparisons for imitation-initialized GNN QR-DQN", "",
        "Relative to **GNN scalar Double DQN** with imitation initialization, the mean change was "
        "**{delta_pp:+.2f} points** with a higher rate in {seeds_ahead} of ten seeds."
        .format(**primary["gnn_warm_dqn"]), "",
        "Relative to **MLP QR-DQN** with imitation initialization, the mean change was "
        "**{delta_pp:+.2f} points** with a higher rate in {seeds_ahead} of ten seeds."
        .format(**primary["warm_qr"]), "",
        "These comparisons describe training variation on new maps from the same generator families. "
        "The earlier study used a different set of maps.", "",
        "## Paired changes in capture rate", "",
        "Each difference subtracts the reference rate within the same seed, layout and start. "
        "SD uses the ten seed-level differences. Gains and losses count episodes with opposite outcomes.",
        "", "| Policy | Reference | Mean (pp) | SD (pp) | Seeds ahead | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in tables["paired"]:
        lines.append("| `{policy}` | `{reference}` | {delta_pp:+.2f} | {delta_sd_pp:.2f} "
                     "| {seeds_ahead}/10 | {gained:,} | {lost:,} |".format(**r))
    lines += [
        "", "Warm starts have additional supervised training. Fine-tuning comparisons against IL "
        "also change the repeat penalty. Compare QR against DQN at the same initialization and "
        "architecture to assess distributional learning.", "",
        "[Summary](summary.csv) · [Seeds](by_seed.csv) · [Maps](by_map.csv) · "
        "[Maps and seeds](by_map_seed.csv) · [Pairs](paired.csv) · [Paired seeds](paired_by_seed.csv)", "",
    ]
    return "\n".join(lines)


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue()


def report(directory, check=False):
    maps, times = references(ROOT / "maps/phase2")
    tables = analyze(directory, maps, times=times)
    outputs = {f"{k}.csv": csv_text(v) for k, v in tables.items()}
    outputs["REPORT.md"] = markdown(tables)
    for filename, text in outputs.items():
        dest = directory / filename
        if check:
            require(dest.read_bytes() == text.encode("utf-8"), f"Stale report file {dest}")
        else:
            temporary = dest.with_suffix(dest.suffix + ".tmp")
            temporary.write_bytes(text.encode("utf-8"))
            temporary.replace(dest)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "runs/phase2")
    parser.add_argument("--check", action="store_true", help="Verify saved tables without writing")
    args = parser.parse_args()
    for row in report(args.dir, args.check)["summary"]:
        print("{policy:<14} {captures:>6}/{episodes}   {capture_pct:.2f}%   "
              "seed SD {seed_sd_pp:.2f} pp   G4 {g4_pct:.2f}%".format(**row))
