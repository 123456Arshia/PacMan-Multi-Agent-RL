"""Reproduce the horizon study's capture results offline using only Python."""
import argparse
from pathlib import Path

import horizon_report as study
from horizon_report import p2


def verify(directory):
    """Read only the map references, two outcome files and seven capture tables."""
    study.verify_hashes(directory / "SHA256SUMS", directory,
                        ("test_episodes.csv", "test_g4.csv"))
    maps, times, families = study.frozen_split()
    g4 = p2.baseline(directory, maps, p2.STARTS)
    steps = {r["map"]: int(r["steps"])
             for r in p2.read(directory / "test_g4.csv", "map steps")}
    cases = p2.episodes(directory, maps, p2.SEEDS, study.POLICIES, p2.STARTS, times)
    tables = study.capture_tables(cases, g4, steps, families)
    for name, rows in tables.items():
        path = directory / (name + ".csv")
        p2.require(path.read_bytes() == p2.csv_text(rows).encode("utf-8"),
                   f"Recomputed capture results differ from {path}")
    return tables


def show(tables):
    rates = {r["policy"]: r for r in tables["summary"]}
    total = sum(rates[k]["episodes"] for k in study.POLICIES)
    seeds = len(p2.SEEDS)
    maps = len({r["map"] for r in tables["by_map"]})
    print(f"Verified {total:,} learned episodes, {len(tables)} tables and "
          f"{len(tables['paired'])} paired contrasts.")
    print(f"{len(study.POLICIES)} methods, {seeds} training seeds each, "
          f"{maps} maps and {maps*p2.STARTS:,} shared starts. G4 ran once per start.")
    print("\nSelected policies                   Capture rate        Seed SD")
    for name in ("horizon_il", "base", "qr", "flow", "nstep", "imitate", "G4"):
        row = rates[name]
        sd = f"{row['seed_sd_pp']:.2f} pp" if name != "G4" else "n/a"
        print(f"{study.NAMES[name]:<32} {row['capture_pct']:>9.2f}% {sd:>16}")
    print("\nHorizon-aware hybrid minus each reference, in percentage points (pp).")
    print("Paired 95% t intervals use training seeds on fixed maps, without multiplicity correction.")
    for r in tables["paired"]:
        if r["policy"] == "horizon_il" and r["reference"] in ("base", "qr", "flow"):
            print(f"{study.NAMES[r['reference']]:<17} {r['delta_pp']:+6.2f} "
                  f"[{r['seed_ci95_low_pp']:+.2f}, {r['seed_ci95_high_pp']:+.2f}]  "
                  f"ahead on {r['seeds_ahead']}/{seeds} seeds and {r['maps_ahead']}/{maps} maps")
    print("\nFor the full audit, fetch the forecasts and follow ../GUIDE.md and the historical audit instructions in results/README.md.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=study.ROOT / "results/horizon",
                     help="Directory with the horizon outcome logs, manifest and capture CSVs")
    try:
        show(verify(cli.parse_args().dir))
    except (OSError, ValueError) as exc:
        cli.exit(1, f"Verification failed. {exc}\n")
