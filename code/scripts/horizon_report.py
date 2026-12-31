"""Check and summarize twelve imitation-initialized GNNs on the horizon P5 split.

Run python3 scripts/horizon_report.py --dir results/horizon. Add --check to verify
the report without writing. The only dependency is the Python standard library.
"""
import argparse
import struct
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from pursuit import phase2_report as p2

HYBRIDS = ("base", "clock", "nstep", "imitate", "priority", "calibrate", "mask",
           "clock_il", "horizon_il", "full")
POLICIES = HYBRIDS + ("qr", "flow")
PAIRS = ([("variant", name, "base") for name in HYBRIDS[1:]]
         + [("control", name, ref) for name in HYBRIDS for ref in ("qr", "flow")]
         + [("control", "qr", "flow"), ("combination", "clock_il", "clock"),
            ("combination", "clock_il", "imitate"), ("combination", "horizon_il", "clock_il"),
            ("combination", "full", "horizon_il")])
NAMES = {"base": "Original hybrid", "clock": "Time input", "nstep": "Five-step targets",
         "imitate": "Teacher KL penalty", "priority": "Prioritized replay",
         "calibrate": "Auxiliary Brier loss", "mask": "Feasible times only",
         "clock_il": "Time input + teacher KL", "horizon_il": "Time input + teacher KL + mask",
         "full": "All six changes", "qr": "QR-DQN", "flow": "Flow matching", "G4": "Scripted G4"}
RAW = ("test_episodes.csv", "test_g4.csv", "forecasts.f32")
FAMILIES = ("maze", "rooms", "open")
PROBABILITIES, PARTICLES = struct.Struct("<101f"), struct.Struct("<16f")
RETURNS = (0.,) + tuple(.99**i for i in range(100))
T_975_DF9 = 2.2621571628540993


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
            p2.require(digest(path) == checksum,
                       f"SHA-256 mismatch for {name}")
    p2.require(required is None or set(required) <= seen, f"Incomplete manifest {manifest}")
    return seen


def frozen_split():
    folder = ROOT / "maps/horizon"
    checked = verify_hashes(folder / "SHA256SUMS", ROOT)
    maps, times = p2.references(folder)
    required = {"maps/horizon/STATS.csv", "maps/horizon/test_set.txt"}
    for m in maps:
        required.update((f"maps/horizon/test/{m}.txt", f"maps/horizon/starts/{m}_test.txt",
                         f"maps/horizon/oracle/{m}.csv"))
    p2.require(required <= checked, "Missing frozen map, start or oracle hashes")
    meta = list(p2.read(folder / "STATS.csv", "map family border decision"))
    counts = Counter((r["family"], r["border"]) for r in meta)
    p2.require({r["map"] for r in meta} == set(maps) and all(r["decision"] == "keep" for r in meta)
               and counts == {(f, b): 2 for f in FAMILIES for b in ("yes", "no")},
               "Incomplete or inconsistent horizon map families")
    return maps, times, {r["map"]: r["family"] for r in meta}


def score(policy, values, observed):
    """Exact CRPS by integrating the squared CDF error between consecutive atoms."""
    p2.require(policy in POLICIES and 0 <= observed <= 1 and all(map(math.isfinite, values)),
               "Invalid policy, outcome or nonfinite forecast")
    if policy in HYBRIDS:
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
    result = dict(predicted_mean=prediction, observed_mean=observed, crps=crps, point_mae=mae,
                  outside_unit_fraction=outside, positive_gap_fraction=gap,
                  point_mae_minus_crps=mae-crps, observed_capture=int(observed > 0))
    if policy in HYBRIDS:
        capture = math.fsum(values[1:]) / total
        result.update(predicted_capture=capture, brier=(capture-result["observed_capture"])**2)
    return result


def forecast_tables(directory, cases, tables):
    """Read the binary stream in the original CSV order after validating all episode keys."""
    totals = defaultdict(Counter)
    count = Counter()
    with (directory / "forecasts.f32").open("rb") as stream:
        for row in p2.read(directory / "test_episodes.csv", "policy map seed start_id"):
            name, m, seed = row["policy"], row["map"], int(row["seed"])
            episode = cases[name, m, seed][int(row["start_id"])]
            codec = PROBABILITIES if name in HYBRIDS else PARTICLES
            payload = stream.read(codec.size)
            p2.require(len(payload) == codec.size, f"Truncated forecast for {name}, {m}, seed {seed}")
            observed = RETURNS[episode.steps] if episode.win else 0.
            totals[name, seed].update(score(name, codec.unpack(payload), observed))
            count[name, seed] += 1
        p2.require(not stream.read(1), "Trailing bytes after final forecast")

    for name in POLICIES:
        combined = Counter()
        n = 0
        for seed in p2.SEEDS:
            size = count[name, seed]
            expected = sum(len(v) for (p, _, s), v in cases.items() if p == name and s == seed)
            p2.require(size == expected and size > 0, f"Wrong forecast count for {name}, seed {seed}")
            sums = totals[name, seed]
            combined.update(sums)
            n += size
            tables["forecasts_by_seed"].append(dict(policy=name, seed=seed, episodes=size,
                **{k: v / size for k, v in sums.items()}))
        tables["forecasts_summary"].append(dict(policy=name, episodes=n,
            **{k: v / n for k, v in combined.items()}))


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

    for factor, policy, ref in PAIRS:
        p2.paired(cases, maps, seeds, starts, factor, policy, ref, tables)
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
    forecast_tables(directory, cases, tables)
    return tables


def markdown(tables):
    rates = {r["policy"]: r["capture_pct"] for r in tables["summary"]}
    pairs = {(r["policy"], r["reference"]): r for r in tables["paired"]}
    lines = [
        "# Pursuit with a 100-step horizon", "",
        "[Training protocol](../../results/horizon/PROTOCOL.md) · [Test layouts](../../maps/horizon/README.md)", "",
        "## Primary comparison", "",
        f"The primary policy, **horizon_il**, captured P5 in **{rates['horizon_il']:.2f}%** of episodes. "
        "It combines time input, a teacher KL penalty and a mask for feasible capture times. "
        "Every learned controller started from the same GNN imitation teacher within each seed.", "",
        "| Reference | Capture | Change (pp) | 95% interval (pp) | Seeds ahead | Maps ahead | Gained | Lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ref in ("base", "qr", "flow", "clock_il"):
        r = pairs["horizon_il", ref]
        lines.append(f"| {NAMES[ref]} | {rates[ref]:.2f}% | "
                     "{delta_pp:+.2f} | [{seed_ci95_low_pp:+.2f}, {seed_ci95_high_pp:+.2f}] | "
                     "{seeds_ahead}/10 | {maps_ahead}/12 | {gained:,} | {lost:,} |".format(**r))
    lines.extend([
        "", "Each difference subtracts the reference rate from the primary policy rate. Gains "
        "and losses count opposite outcomes on the same map, start and seed.", "",
        "## Individual changes and combinations", "",
        "The first six changes modify the original hybrid one at a time. Differences below "
        "compare each hybrid variant with that baseline. SD measures variation across training seeds.", "",
        "| Policy | Design | Capture | Seed SD (pp) | Change (pp) | 95% interval (pp) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for r in tables["summary"]:
        name = r["policy"]
        label = f"**{name}**" if name == "horizon_il" else name
        sd = f"{r['seed_sd_pp']:.2f}" if name != "G4" else "—"
        change = pairs.get((name, "base"))
        delta = ("{delta_pp:+.2f} | [{seed_ci95_low_pp:+.2f}, {seed_ci95_high_pp:+.2f}]"
                 .format(**change) if change else "— | —")
        lines.append(f"| {label} | {NAMES[name]} | {r['capture_pct']:.2f}% | {sd} | {delta} |")
    lines.extend([
        "", "Each learned rate covers 24,000 episodes. Ten training seeds share 200 starts "
        "on each of 12 layouts. G4 has a single replay of those 2,400 starts. Exploratory "
        "two-sided Student t intervals use ten paired seed differences with nine degrees of freedom. "
        "They assume independent seeds with approximately normal differences, condition on "
        "these maps and starts, and make no adjustment for multiple comparisons.", "",
        "## First-action forecasts", "",
        "| Policy | Capture forecast | Actual capture | Brier | Predicted return | Observed return | CRPS | Point MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tables["forecasts_summary"]:
        name = r["policy"]
        chance = f"{r['predicted_capture']:.2%}" if name in HYBRIDS else "—"
        brier = f"{r['brier']:.4f}" if name in HYBRIDS else "—"
        lines.append(f"| {name} | {chance} | {r['observed_capture']:.2%} | {brier} | "
                     "{predicted_mean:.4f} | {observed_mean:.4f} | {crps:.4f} | {point_mae:.4f} |".format(**r))
    lines.extend([
        "", "Hybrid forecasts assign probability to timeout and each of 100 capture steps. "
        "Probabilities are normalized within a sum tolerance of 0.00001. The Brier score "
        "averages squared errors of capture probability against binary outcomes. QR-DQN and "
        "flow matching provide 16 equally weighted return particles without an explicit "
        "capture probability.", "",
        "Timeouts return zero and capture at step k returns 0.99 raised to the power k − 1. "
        "The continuous ranked probability score (CRPS) integrates squared differences between "
        "forecast and observed cumulative distributions. Point MAE averages the absolute error "
        "of the forecast mean. Lower scores are better. Each policy generates its own outcomes, "
        "which limits claims about calibration. The CSVs also give forecast mass outside [0, 1] "
        "and strictly between zero and the smallest positive return, 0.99^99, without clipping.", "",
        "[Summary](summary.csv) · [Seeds](by_seed.csv) · [Maps](by_map.csv) · "
        "[Map by seed](by_map_seed.csv) · [Families](by_family.csv) · [All pairs](paired.csv) · "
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
    cli.add_argument("--dir", type=Path, default=ROOT / "results/horizon")
    cli.add_argument("--check", action="store_true", help="Verify outputs without writing")
    args = cli.parse_args()
    for row in report(args.dir, args.check)["summary"]:
        print("{policy:<16} {captures:>6}/{episodes}  {capture_pct:.2f}%".format(**row))
