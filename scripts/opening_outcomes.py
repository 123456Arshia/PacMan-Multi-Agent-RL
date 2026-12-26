"""Post hoc, descriptive comparison of first-move optimality and final captures.

Each pair has the same map, start and training seed. Both openings can be
oracle-optimal even when the chosen moves differ. The opening categories depend
on the controllers, so conditioning on them does not estimate a causal effect.
"""
import argparse
from collections import Counter

from check_study import verify
from horizon_report import ROOT, p2

PRIMARY = "horizon_il"
REFERENCES = ("base", "qr", "flow")
GROUPS = ("both", "primary_only", "reference_only", "neither")


def partition(primary, reference):
    """Return outcome counts for the four mutually exclusive opening groups."""
    p2.require(primary.keys() == reference.keys(), "Unmatched episode keys")
    counts = {name: Counter() for name in GROUPS}
    for key, (optimal, win) in primary.items():
        ref_optimal, ref_win = reference[key]
        if optimal:
            group = "both" if ref_optimal else "primary_only"
        else:
            group = "reference_only" if ref_optimal else "neither"
        if win == ref_win:
            result = "both_capture" if win else "both_timeout"
        else:
            result = "gained" if win else "lost"
        counts[group][result] += 1
    return counts


def analyze(directory):
    # Validate all raw outcomes, including the encoding of first_error, and
    # independently reconstruct the published contrasts before stratification.
    checked = verify(directory)
    paired = {r["reference"]: r for r in checked["paired"] if r["policy"] == PRIMARY}
    episodes = {k: {} for k in (PRIMARY, *REFERENCES)}
    fields = "policy map start_id seed first_error captured"
    for row in p2.read(directory / "test_episodes.csv", fields):
        policy = row["policy"]
        if policy in episodes:
            key = row["map"], int(row["start_id"]), int(row["seed"])
            error = row["first_error"]
            optimal = not error or int(error) > 1
            episodes[policy][key] = optimal, int(row["captured"])

    rows = []
    for ref in REFERENCES:
        counts = partition(episodes[PRIMARY], episodes[ref])
        total = sum(counts.values(), Counter())
        expected = paired[ref]
        p2.require(total.total() == expected["episodes"] and
                   all(total[k] == expected[k] for k in ("gained", "lost")),
                   f"Opening strata disagree with the paired comparison for {ref}")
        for group, c in counts.items():
            net = c["gained"] - c["lost"]
            rows.append(dict(policy=PRIMARY, reference=ref, optimal_opening=group,
                             pairs=c.total(), both_capture=c["both_capture"],
                             both_timeout=c["both_timeout"], gained=c["gained"],
                             lost=c["lost"], net_captures=net,
                             contribution_pp=100 * net / total.total()))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Verify the existing CSV without writing")
    args = cli.parse_args()
    folder = ROOT / "results/horizon"
    path = folder / "opening_outcomes.csv"
    content = p2.csv_text(analyze(folder)).encode("utf-8")
    if args.check:
        p2.require(content == path.read_bytes(), f"Stale opening diagnostics in {path}")
        print("Verified opening groups and matched outcomes for all three comparisons.")
    else:
        path.write_bytes(content)
        print(content.decode(), end="")
