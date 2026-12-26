"""Compare both flow policies with the five archived Phase 2 GNN controllers.

From the repository root run python3 scripts/flow_report.py --dir results/flow.
Use --check to verify an existing report. Only Python's standard library is needed.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from pursuit import phase2_report as p2

ARCHIVE = ROOT / "results/phase2"
MAPS = ROOT / "maps/phase2"
RAW = ("test_episodes.csv", "test_g4.csv")
FLOWS = ("gnn_flow", "gnn_warm_flow")
POLICIES = ("gnn_il", "gnn_dqn", "gnn_qr", "gnn_flow",
            "gnn_warm_dqn", "gnn_warm_qr", "gnn_warm_flow")
FAMILIES = ("maze", "rooms", "open")
NAMES = {"gnn_il": "Imitation", "gnn_dqn": "Double DQN", "gnn_qr": "QR-DQN",
         "gnn_flow": "Flow", "gnn_warm_dqn": "Warm Double DQN",
         "gnn_warm_qr": "Warm QR-DQN", "gnn_warm_flow": "Warm flow", "G4": "Scripted G4"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hashes(folder, names):
    """Verify only consumed inputs, so re-rendering a derived report is safe."""
    hashes = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(maxsplit=1)
        name = str(Path(name.lstrip("*")))
        p2.require(name not in hashes, f"Duplicate hash for {name}")
        hashes[name] = checksum
    for name in names:
        p2.require(name in hashes and hashes[name] == digest(folder / name),
                   f"Missing or invalid SHA-256 for {folder / name}")


def frozen_split():
    """Bind the split and its metadata to the original Phase 2 run."""
    verify_hashes(ARCHIVE, (*RAW, "run.json"))
    source = json.loads((ARCHIVE / "run.json").read_text())["source"]
    p2.require(source["maps/phase2/SHA256SUMS"] == digest(MAPS / "SHA256SUMS"),
               "Phase 2 split manifest changed")
    hashes = {}
    for line in (MAPS / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        path = (ROOT / name).resolve()
        p2.require(ROOT in path.parents and name not in hashes and digest(path) == checksum,
                   f"Bad map file {name}")
        hashes[name] = checksum
    maps, times = p2.references(MAPS)
    meta = list(p2.read(MAPS / "STATS.csv", "map family border decision"))
    expected = ["STATS.csv", "test_set.txt", *(f"oracle/{m}.csv" for m in maps)]
    p2.require(all(f"maps/phase2/{f}" in hashes for f in expected), "Missing split hashes")
    expected_counts = {(f, b): 2 for f in FAMILIES for b in ("yes", "no")}
    p2.require({r["map"] for r in meta} == set(maps) and all(r["decision"] == "keep" for r in meta)
               and Counter((r["family"], r["border"]) for r in meta) == expected_counts,
               "Incomplete or inconsistent map families")
    return maps, times, {r["map"]: r["family"] for r in meta}


def g4(directory, maps, starts):
    captures = p2.baseline(directory, maps, starts)
    steps = {r["map"]: int(r["steps"]) for r in p2.read(directory / "test_g4.csv", "map steps")}
    return captures, steps


def summarize(cases, captures, steps, groups, seeds=p2.SEEDS, starts=p2.STARTS):
    """Pool equal-sized groups of maps. G4 has one replay and no training seed."""
    maps = tuple(groups)
    tables = defaultdict(list)

    def group(table, selected, **meta):
        for name in POLICIES:
            counts = p2.metrics(cases, captures, name, selected, seeds, starts)
            tables[table].append(dict(**meta, policy=name, **counts))
        wins = sum(captures[m] for m in selected)
        moves = sum(steps[m] for m in selected)
        n = len(selected) * starts
        tables[table].append(dict(**meta, policy="G4", captures=wins, episodes=n,
                                  capture_pct=100*wins/n, g4_pct=100*wins/n, gap_pp=0.,
                                  steps=moves, mean_steps=moves/n))

    group("summary", maps)
    for m in maps:
        group("by_map", [m], map=m, family=groups[m])
    for f in FAMILIES:
        group("by_family", [m for m in maps if groups[m] == f], family=f)
    for name in POLICIES:
        for seed in seeds:
            row = p2.metrics(cases, captures, name, maps, [seed], starts)
            tables["by_seed"].append(dict(policy=name, seed=seed, **row))
            for m in maps:
                one = p2.metrics(cases, captures, name, [m], [seed], starts)
                tables["by_map_seed"].append(dict(map=m, family=groups[m], policy=name,
                                                  seed=seed, **one))

    # Exact pairings use (map, seed, start_id) and allow arbitrary input row order.
    for policy, prefix in zip(FLOWS, ("gnn_", "gnn_warm_")):
        for objective in ("dqn", "qr"):
            p2.paired(cases, maps, seeds, starts, "return", policy, prefix + objective, tables)
        p2.paired(cases, maps, seeds, starts, "imitation", policy, "gnn_il", tables)
    p2.paired(cases, maps, seeds, starts, "initialization", FLOWS[1], FLOWS[0], tables)
    wins = {(r["policy"], r["map"]): r["captures"] for r in tables["by_map"]}
    for row in tables["paired"]:
        gaps = [wins[row["policy"], m] - wins[row["reference"], m] for m in maps]
        row.update(maps_ahead=sum(x > 0 for x in gaps), maps_tied=gaps.count(0),
                   maps_behind=sum(x < 0 for x in gaps))
        if len(seeds) == 10:
            # Two-sided Student t interval using ten paired seed differences, df=9.
            margin = 2.2621571628540993 * row["delta_sd_pp"] / (10 ** .5)
            row.update(seed_ci95_low_pp=row["delta_pp"] - margin,
                       seed_ci95_high_pp=row["delta_pp"] + margin)
    return tables


def analyze(directory):
    verify_hashes(directory, RAW)
    maps, times, groups = frozen_split()
    captures, steps = g4(ARCHIVE, maps, p2.STARTS)
    p2.require((captures, steps) == g4(directory, maps, p2.STARTS),
               "G4 capture or step counts differ from Phase 2")
    cases = p2.episodes(directory, maps, p2.SEEDS, FLOWS, p2.STARTS, times)
    cases.update(p2.episodes(ARCHIVE, maps, p2.SEEDS, p2.POLICIES, p2.STARTS, times))
    return summarize(cases, captures, steps, groups)


def markdown(tables):
    means = {r["policy"]: r for r in tables["summary"]}
    pairs = {(r["policy"], r["reference"]): r for r in tables["paired"]}
    lines = [
        "# Conditional flow matching for two-agent pursuit", "",
        "[Protocol](../../results/flow/PROTOCOL.md) · [Phase 2 comparison](../../results/phase2/REPORT.md)", "",
        "## Flow matching compared with quantile regression", "",
    ]
    for name, ref, init in (("gnn_warm_flow", "gnn_warm_qr", "Primary comparison with imitation initialization"),
                            ("gnn_flow", "gnn_qr", "Random initialization")):
        diff = pairs[name, ref]
        lines.extend([f"### {init}", "",
                      f"Flow matching captured P5 in **{means[name]['capture_pct']:.2f}%** of episodes "
                      f"and QR-DQN in **{means[ref]['capture_pct']:.2f}%**. The paired difference was "
                      f"{diff['delta_pp']:+.2f} percentage points (SD {diff['delta_sd_pp']:.2f}). "
                      f"Flow matching led on {diff['maps_ahead']} of 12 maps and in "
                      f"{diff['seeds_ahead']} of 10 seeds.", ""])
    lines.extend([
        "## Capture and action quality", "",
        "All learned methods use a GNN on the graph of joint moves. The comparison reuses the "
        "12 layouts and 2,400 starts from Phase 2. Each training seed faced the same 200 starts "
        "per map against P5 with a 100-step limit. These results describe a previously studied benchmark.", "",
        "| Controller | Captures | Rate | Seed SD (pp) | vs G4 (pp) | Optimal in play |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, row in means.items():
        line = (f"| {NAMES[name]} | {row['captures']:,} / {row['episodes']:,} "
                f"| {row['capture_pct']:.2f}% |")
        if name == "G4":
            lines.append(line + " — | — | — |")
        else:
            lines.append(line + " {seed_sd_pp:.2f} | {gap_pp:+.2f} | {in_play_pct:.2f}% |".format(**row))
    lines.extend([
        "", "Each learned rate pools ten training seeds. SD is the sample standard deviation "
        "across those seeds. G4 has one replay. In-play optimality weights each decision equally "
        "and accepts any move pair minimizing the worst-case time to capture against P5.", "",
        "## Paired outcomes", "",
        "The difference is the flow controller's capture rate minus the reference rate, in percentage "
        "points. Gains and losses count changed outcomes for the same layout, seed and start. "
        "The paired SD uses the ten seed-level differences. The paired CSV also reports "
        "exploratory 95% Student t intervals on these differences, with nine degrees of freedom. "
        "They condition on the fixed maps and starts and assume independent seeds.", "",
        "| Controller | Reference | Difference | SD | Seeds ahead | Maps ahead | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tables["paired"]:
        lines.append(f"| {NAMES[r['policy']]} | {NAMES[r['reference']]} | "
                     "{delta_pp:+.2f} | {delta_sd_pp:.2f} | {seeds_ahead}/10 | "
                     "{maps_ahead}/12 | {gained:,} | {lost:,} |".format(**r))
    lines.extend([
        "", "Warm models receive supervised imitation pretraining. The imitation policy uses a "
        "repeat penalty while RL policies act greedily. Differences from imitation combine both "
        "the learning objective and this change to the decision rule. Capture alone cannot establish "
        "how well a model estimates the return distribution.", "",
        "## Capture by layout family", "",
        "Each family has four maps with two bordered and two wrapping layouts. Each learned rate "
        "uses 8,000 episodes from 800 starts.", "",
        "| Controller | Maze | Rooms | Open |", "|---|---:|---:|---:|",
    ])
    family = {(r["policy"], r["family"]): (Decimal(100*r["captures"]) /
              r["episodes"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
              for r in tables["by_family"]}
    for name in means:
        values = " | ".join(f"{family[name, f]:.2f}%" for f in FAMILIES)
        lines.append(f"| {NAMES[name]} | {values} |")
    lines.extend([
        "", "The comparison checks the input hashes, G4 captures and steps, episode coverage, "
        "and each start's oracle time against the Phase 2 archive.", "",
        "[Summary](summary.csv) · [Maps](by_map.csv) · [Families](by_family.csv) · "
        "[Seeds](by_seed.csv) · [Maps by seed](by_map_seed.csv) · [Pairs](paired.csv) · "
        "[Paired seeds](paired_by_seed.csv)", "",
    ])
    return "\n".join(lines)


def report(directory, check=False):
    tables = analyze(directory)
    outputs = {f"{name}.csv": p2.csv_text(rows) for name, rows in tables.items()}
    outputs["REPORT.md"] = markdown(tables)
    for name, text in outputs.items():
        path = directory / name
        if check:
            p2.require(path.read_bytes() == text.encode("utf-8"), f"Stale report file {path}")
        else:
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(text.encode("utf-8"))
            tmp.replace(path)
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/flow")
    cli.add_argument("--check", action="store_true", help="Verify saved outputs without writing")
    args = cli.parse_args()
    for row in report(args.dir, args.check)["summary"]:
        print("{policy:<14} {captures:>6}/{episodes}  {capture_pct:.2f}%".format(**row))
