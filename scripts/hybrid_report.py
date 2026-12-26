"""Check and summarize three imitation-initialized GNNs on the hybrid P5 split.

Run python3 scripts/hybrid_report.py --dir results/hybrid. Add --check to verify
the report without writing. The only dependency is the Python standard library.
"""
import argparse
import csv
import hashlib
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from pursuit import phase2_report as p2

HYBRID, QR, FLOW = POLICIES = ("gnn_warm_hybrid", "gnn_warm_qr", "gnn_warm_flow")
NAMES = {HYBRID: "Hybrid", QR: "QR-DQN", FLOW: "Flow matching", "G4": "Scripted G4"}
RAW = ("test_episodes.csv", "test_g4.csv", "forecasts.csv")
FAMILIES = ("maze", "rooms", "open")
KEYS = ("map", "seed", "policy", "start_id")
Z = tuple(f"z{i}" for i in range(101))
RETURNS = (0.,) + tuple(.99**i for i in range(100))
T_975_DF9 = 2.2621571628540993


def verify_hashes(manifest, base, required=None):
    """Verify all listed map assets or just the three result inputs consumed here."""
    seen = set()
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(maxsplit=1)
        name = str(Path(name.lstrip("*")))
        path = (base / name).resolve()
        p2.require(name not in seen and base.resolve() in path.parents, f"Bad hash entry {name}")
        seen.add(name)
        if required is None or name in required:
            p2.require(hashlib.sha256(path.read_bytes()).hexdigest() == checksum,
                       f"SHA-256 mismatch for {name}")
    p2.require(required is None or set(required) <= seen, f"Incomplete manifest {manifest}")
    return seen


def frozen_split():
    folder = ROOT / "maps/hybrid"
    checked = verify_hashes(folder / "SHA256SUMS", ROOT)
    maps, times = p2.references(folder)
    required = {"maps/hybrid/STATS.csv", "maps/hybrid/test_set.txt"}
    for m in maps:
        required.update((f"maps/hybrid/test/{m}.txt", f"maps/hybrid/starts/{m}_test.txt",
                         f"maps/hybrid/oracle/{m}.csv"))
    p2.require(required <= checked, "Missing frozen map, start or oracle hashes")
    meta = list(p2.read(folder / "STATS.csv", "map family border decision"))
    counts = Counter((r["family"], r["border"]) for r in meta)
    p2.require({r["map"] for r in meta} == set(maps) and all(r["decision"] == "keep" for r in meta)
               and counts == {(f, b): 2 for f in FAMILIES for b in ("yes", "no")},
               "Incomplete or inconsistent hybrid map families")
    return maps, times, {r["map"]: r["family"] for r in meta}


def score(policy, values, observed):
    """Exact CRPS by integrating the squared CDF error between consecutive atoms."""
    p2.require(policy in POLICIES and 0 <= observed <= 1 and all(map(math.isfinite, values)),
               "Invalid policy, outcome or nonfinite forecast")
    if policy == HYBRID:
        p2.require(len(values) == 101 and all(0 <= v <= 1 for v in values),
                   "Expected 101 valid probabilities")
        total = math.fsum(values)
        p2.require(abs(total - 1) <= 1e-5, "Forecast probabilities must sum to one")
        atoms = [(x, p/total) for x, p in zip(RETURNS, values)]
    else:
        p2.require(len(values) == 16, "Expected 16 return particles")
        atoms = [(x, 1/16) for x in values]
    prediction = math.fsum(x*w for x, w in atoms)
    outside = math.fsum(w for x, w in atoms if x < 0 or x > 1)
    gap = math.fsum(w for x, w in atoms if 0 < x < RETURNS[-1])
    # Adding the observation with zero mass splits the interval where its CDF jumps.
    atoms.append((observed, 0.))
    atoms.sort()
    previous = atoms[0][0]
    crps = cdf = 0.
    for x, weight in atoms:
        crps += (x - previous) * (cdf - (previous >= observed))**2
        cdf += weight
        previous = x
    mae = abs(prediction - observed)
    p2.require(all(map(math.isfinite, (crps, mae, prediction))), "Nonfinite forecast score")
    return dict(predicted_mean=prediction, observed_mean=observed, crps=crps, point_mae=mae,
                outside_unit_fraction=outside, positive_gap_fraction=gap,
                point_mae_minus_crps=mae-crps)


def forecast_tables(path, cases, tables):
    """Join every forecast to the outcome of its own policy, regardless of row order."""
    pending = {key: set(episodes) for key, episodes in cases.items()}
    scores = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        p2.require(len(header) == len(KEYS + Z) and set(header) == set(KEYS + Z),
                   "Expected four key columns and z0 through z100")
        for row in reader:
            p2.require(None not in row and None not in row.values(), "Malformed forecast row")
            name, m, seed = key = row["policy"], row["map"], int(row["seed"])
            i = int(row["start_id"])
            p2.require(key in pending and i in pending[key], f"Unmatched or duplicate forecast {key} {i}")
            pending[key].remove(i)
            episode = cases[key][i]
            fields = Z if name == HYBRID else Z[:16]
            p2.require(name == HYBRID or not any(row[k] for k in Z[16:]),
                       f"Expected blank particle padding {key} {i}")
            predicted = [float(row[k]) for k in fields]
            observed = RETURNS[episode.steps] if episode.win else 0.
            scores[name, seed].append(score(name, predicted, observed))
    p2.require(not any(pending.values()), "Missing forecasts")

    def aggregate(rows):
        return dict(episodes=len(rows),
                    **{k: math.fsum(r[k] for r in rows)/len(rows) for k in rows[0]})

    for name in POLICIES:
        pooled = []
        for seed in p2.SEEDS:
            rows = scores[name, seed]
            pooled.extend(rows)
            tables["forecasts_by_seed"].append(dict(policy=name, seed=seed, **aggregate(rows)))
        tables["forecasts_summary"].append(dict(policy=name, **aggregate(pooled)))


def capture_tables(cases, g4, steps, families):
    tables = defaultdict(list)
    maps, seeds, starts = tuple(families), p2.SEEDS, p2.STARTS

    def group(table, selected, **meta):
        for name in POLICIES:
            result = p2.metrics(cases, g4, name, selected, seeds, starts)
            tables[table].append(dict(**meta, policy=name, **result))
        n = len(selected) * starts
        wins, moves = sum(g4[m] for m in selected), sum(steps[m] for m in selected)
        tables[table].append(dict(**meta, policy="G4", captures=wins, episodes=n,
                                  capture_pct=100*wins/n, g4_pct=100*wins/n, gap_pp=0.,
                                  steps=moves, mean_steps=moves/n))

    group("summary", maps)
    for m in maps:
        group("by_map", [m], map=m, family=families[m])
    for f in FAMILIES:
        group("by_family", [m for m in maps if families[m] == f], family=f)
    for name in POLICIES:
        for seed in seeds:
            row = p2.metrics(cases, g4, name, maps, [seed], starts)
            tables["by_seed"].append(dict(policy=name, seed=seed, **row))
            for m in maps:
                row = p2.metrics(cases, g4, name, [m], [seed], starts)
                tables["by_map_seed"].append(dict(map=m, family=families[m], policy=name,
                                                  seed=seed, **row))

    for policy, ref in combinations(POLICIES, 2):
        p2.paired(cases, maps, seeds, starts, "return", policy, ref, tables)
    wins = {(r["policy"], r["map"]): r["captures"] for r in tables["by_map"]}
    for row in tables["paired"]:
        gaps = [wins[row["policy"], m] - wins[row["reference"], m] for m in maps]
        margin = T_975_DF9 * row["delta_sd_pp"] / math.sqrt(len(seeds))
        row.update(maps_ahead=sum(x > 0 for x in gaps), maps_tied=gaps.count(0),
                   maps_behind=sum(x < 0 for x in gaps), seed_ci95_low_pp=row["delta_pp"]-margin,
                   seed_ci95_high_pp=row["delta_pp"]+margin)
    return tables


def analyze(directory):
    verify_hashes(directory / "SHA256SUMS", directory, RAW)
    maps, times, families = frozen_split()
    g4 = p2.baseline(directory, maps, p2.STARTS)
    steps = {r["map"]: int(r["steps"]) for r in p2.read(directory / "test_g4.csv", "map steps")}
    cases = p2.episodes(directory, maps, p2.SEEDS, POLICIES, p2.STARTS, times)
    tables = capture_tables(cases, g4, steps, families)
    forecast_tables(directory / "forecasts.csv", cases, tables)
    return tables


def markdown(tables):
    rows = tables["summary"]
    rates = {r["policy"]: r["capture_pct"] for r in rows}
    lines = [
        "# Comparing three imitation-initialized graph policies", "",
        "[Training protocol](../../results/hybrid/PROTOCOL.md) · [Test layouts](../../maps/hybrid/README.md)", "",
        f"Hybrid captured P5 in **{rates[HYBRID]:.2f}%** of episodes. QR-DQN reached "
        f"**{rates[QR]:.2f}%** and flow matching reached **{rates[FLOW]:.2f}%**. "
        "All three controllers faced the same 200 starts per layout on 12 new maps, "
        "with a 100-step limit. Each of ten training seeds reused all 2,400 starts.", "",
        "All three GNNs start from the same imitation teacher within each seed. Hybrid estimates "
        "the probability of capture and the time to capture conditional on success. Its output "
        "capacity, imitation scaling and treatment of rewards also differ from the two controls. "
        "The comparison measures the combined effect of those choices.", "",
        "## Capture and decision quality", "",
        "| Controller | Captures | Rate | Seed SD (pp) | vs G4 (pp) | Optimal in play |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        line = (f"| {NAMES[r['policy']]} | {r['captures']:,} / {r['episodes']:,} "
                f"| {r['capture_pct']:.2f}% |")
        if r["policy"] == "G4":
            lines.append(line + " — | — | — |")
        else:
            lines.append(line + " {seed_sd_pp:.2f} | {gap_pp:+.2f} | {in_play_pct:.2f}% |".format(**r))
    lines.extend([
        "", "SD measures variation across training seeds. Scripted G4 has one replay. "
        "In-play optimality pools all decisions and accepts any pair minimizing the worst-case "
        "time to capture against P5. Each controller visits its own sequence of states.", "",
        "## Paired changes in capture rate", "",
        "| Controller − reference | Change (pp) | 95% interval (pp) | Seeds ahead | Maps ahead | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tables["paired"]:
        lines.append(f"| {NAMES[r['policy']]} − {NAMES[r['reference']]} | "
                     "{delta_pp:+.2f} | [{seed_ci95_low_pp:+.2f}, {seed_ci95_high_pp:+.2f}] "
                     "| {seeds_ahead}/10 | {maps_ahead}/12 | {gained:,} | {lost:,} |".format(**r))
    lines.extend([
        "", "Gains and losses count changed outcomes at the same seed, map and start. "
        "The two-sided Student t intervals use ten paired seed differences (nine degrees of freedom). "
        "They assume independent seeds with approximately normal differences, condition on the "
        "fixed test layouts and starts, and make no adjustment for multiple comparisons.", "",
        "## Capture by layout family", "",
        "| Controller | Maze | Rooms | Open |", "|---|---:|---:|---:|",
    ])
    family = {(r["policy"], r["family"]): r["capture_pct"] for r in tables["by_family"]}
    for name in rates:
        values = " | ".join(f"{family[name, f]:.2f}%" for f in FAMILIES)
        lines.append(f"| {NAMES[name]} | {values} |")
    lines.extend([
        "", "Each family contains two bordered and two wrapping maps and contributes "
        "8,000 episodes per learned policy.", "",
        "## Return forecasts for the first action", "",
        "| Controller | Predicted mean | Observed mean | CRPS | Point MAE | Outside [0, 1] | Positive gap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tables["forecasts_summary"]:
        lines.append(f"| {NAMES[r['policy']]} | "
                     "{predicted_mean:.4f} | {observed_mean:.4f} | {crps:.4f} | {point_mae:.4f} "
                     "| {outside_unit_fraction:.2%} | {positive_gap_fraction:.2%} |".format(**r))
    lines.extend([
        "", "Timeouts return zero. Captures on step k return 0.99 raised to the power k − 1. "
        "Hybrid assigns probabilities to timeout and each of the 100 possible capture steps. "
        "Probabilities must sum to one within 0.00001 and are normalized within that tolerance. "
        "QR-DQN and flow matching each contribute 16 equally weighted return particles. "
        "All values are on the original reward scale and scored without clipping.", "",
        "The continuous ranked probability score (CRPS) integrates squared error between the "
        "forecast and observed cumulative distributions. Point MAE is the mean absolute error "
        "of the predicted mean. Lower values are better. The support columns give the mean "
        "forecast mass outside [0, 1] and strictly between zero and 0.99^99, the smallest "
        "positive return. The two checks cover only those regions. Hybrid excludes both by "
        "construction. Each controller generates its own outcomes, which limits comparisons "
        "of calibration between policies. The forecast CSVs express support mass as fractions "
        "and report the point MAE minus CRPS as a comparison with predicting only the mean.", "",
        "[Summary](summary.csv) · [Seeds](by_seed.csv) · [Maps](by_map.csv) · "
        "[Map by seed](by_map_seed.csv) · [Families](by_family.csv) · [Pairs](paired.csv) · "
        "[Paired seeds](paired_by_seed.csv) · [Forecasts](forecasts_summary.csv) · "
        "[Forecasts by seed](forecasts_by_seed.csv)", "",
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
    cli.add_argument("--dir", type=Path, default=ROOT / "results/hybrid")
    cli.add_argument("--check", action="store_true", help="Verify outputs without writing")
    args = cli.parse_args()
    for row in report(args.dir, args.check)["summary"]:
        print("{policy:<16} {captures:>6}/{episodes}  {capture_pct:.2f}%".format(**row))
