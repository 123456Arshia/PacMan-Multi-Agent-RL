"""Compare capture within 100 moves on the training maps and on maps never trained on.

Run python3 scripts/known_vs_new.py, or add --check to verify the CSV and paper table.
Needs NumPy only. Plays no games. The 24 known maps come from the retrospective replay in
results/controls/review and the 36 new maps from the matched study's episode archive.

The two map sets are different layouts from the same generators, so one set may be harder
by chance. Intervals follow the study protocol. They redraw the ten seeds once for both
sets and redraw the maps of each set, pooled over map types. This comparison was not in
the protocol, and the known-map games were replayed after the new-map results were known.
"""
import argparse
import csv
import io
import json
import re
from decimal import Decimal, DecimalException

import numpy as np

import controls_report as c
from paper_tables import output_table
from replay_provenance import verify_summary, verify_training

ROOT = c.ROOT
REVIEW = c.DATA/"review"
NEW = "controls", "controls", "P5"
CSV = ROOT/"results/known_vs_new.csv"
CSV_TOLERANCE = Decimal("0.001")
FAMILIES = "maze", "rooms", "open"
GROUPS = tuple((family, border) for family in FAMILIES for border in ("b", "nb"))
SHOWN = (("teacher", "Frozen teacher"), ("hybrid_n5", "Hybrid, five-step targets"),
         ("qr_n5", "QR-DQN, five-step targets"), ("flow_n5", "Grid flow, five-step targets"))


def group(name):
    """Family and border type, read from the map's name."""
    return re.search(r"(maze|rooms|open)_(nb|b)_", name).groups()


def known_rates():
    """Capture percentages on the training maps as [map, seed] arrays."""
    path = REVIEW/"training_replay.npz"
    with np.load(path) as f:
        maps, names, won = f["maps"].tolist(), f["names"].tolist(), f["captured"]
        verify_training(ROOT, c.ARMS, json.loads(str(f["meta"])), maps, names)
        steps = f["steps"]
    c.require(won.shape == steps.shape == (24, len(names), 100) and won.dtype == bool
              and (steps >= 1).all() and (steps <= 100).all() and ((steps == 100) | won).all(),
              "Invalid training replay episodes")
    rates = {}
    for k in ("teacher",) + c.ARMS:
        rates[k] = 100*won[:, [names.index(f"{k}/{s}") for s in range(10)]].mean(2)
    return maps, rates


def new_rates(study):
    """Capture percentages on the 36 new maps at the long budget."""
    label = {k: f"controls/{k}/{c.LONG}" for k in c.ARMS} | {"teacher": "teacher/greedy/0"}
    return study.maps[NEW], {k: study.rate[NEW + (v,)] for k, v in label.items()}


def map_weights(maps, groups, rng):
    """Bootstrap weights over the maps in these groups, drawn from one pool."""
    where = [i for i, m in enumerate(maps) if group(m) in groups]
    weights = np.zeros((c.DRAWS, len(maps)))
    weights[:, where] = rng.multinomial(len(where), np.full(len(where), 1/len(where)), c.DRAWS)/len(where)
    return weights


def compare(known_maps, known, new_maps, new):
    out = []
    for family in ("all",) + FAMILIES:
        groups = [g for g in GROUPS if family in ("all", g[0])]
        rng = np.random.default_rng(20261231)
        seeds = rng.multinomial(10, np.full(10, .1), c.DRAWS)/10
        wk, wn = map_weights(known_maps, groups, rng), map_weights(new_maps, groups, rng)
        sides = [[i for i, m in enumerate(maps) if group(m) in groups] for maps in (known_maps, new_maps)]
        for k in ("teacher",) + c.ARMS:
            a, b = known[k][sides[0]].mean(), new[k][sides[1]].mean()
            draw_a, draw_b = (((w @ rate[k])*seeds).sum(1) for w, rate in ((wk, known), (wn, new)))
            row = dict(maps=family, controller=k, known_maps=len(sides[0]), new_maps=len(sides[1]))
            for name, value, draws in (("known", a, draw_a), ("new", b, draw_b),
                                       ("new_minus_known", b - a, draw_b - draw_a)):
                low, high = np.percentile(draws, [2.5, 97.5])
                row |= {f"{name}_pct" if name != "new_minus_known" else "new_minus_known_pp": value,
                        f"{name}_low": low, f"{name}_high": high}
            out.append(row)
    return out


def number(value, signed=False):
    text = f"{value:{'+' if signed else ''}.1f}"
    return "0.0" if text in ("-0.0", "+0.0") else text


def table(rows):
    lines = ["% Written by scripts/known_vs_new.py"]
    for k, label in SHOWN:
        r = next(r for r in rows if r["maps"] == "all" and r["controller"] == k)
        lines.append(f"{label} & {number(r['known_pct'])} & {number(r['new_pct'])} & "
                     f"${number(r['new_minus_known_pp'], True)}$ & "
                     f"$[{number(r['new_minus_known_low'])}, {number(r['new_minus_known_high'])}]$\\\\")
    return "\n".join(lines) + "\n"


def comparison(study):
    """Reconstruct the comparison before either writing tables or plotting them."""
    known_maps, known = known_rates()
    new_maps, new = new_rates(study)
    with (REVIEW / "training.csv").open() as f:
        verify_summary(list(csv.DictReader(f)), c.ARMS, {k: v.mean() for k, v in known.items()},
                       {k: v.mean() for k, v in new.items()})
    for maps, each in ((known_maps, 4), (new_maps, 6)):
        c.require(all(sum(group(m) == g for m in maps) == each for g in GROUPS), "Unbalanced map groups")
    c.require(not set(known_maps) & set(new_maps), "A new map was also a training map")
    return compare(known_maps, known, new_maps, new)


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    return stream.getvalue()


def check_csv(rows):
    """Allow small numerical differences across platforms, keeping map counts and labels exact."""
    stale = "Stale results/known_vs_new.csv, run python3 scripts/known_vs_new.py"
    expected = list(csv.reader(io.StringIO(csv_text(rows))))
    try:
        saved = list(csv.reader(io.StringIO(CSV.read_text()), strict=True))
        c.require(len(saved) == len(expected) and saved[0] == expected[0], stale)
        for i, (old, new) in enumerate(zip(saved[1:], expected[1:]), 2):
            c.require(len(old) == len(new), f"{stale} (row {i})")
            for key, a, b in zip(expected[0], old, new):
                if key in ("maps", "controller", "known_maps", "new_maps"):
                    valid = a == b
                else:
                    # Compare decimal strings so a difference of exactly 0.001 is accepted.
                    x, y = Decimal(a), Decimal(b)
                    valid = x.is_finite() and y.is_finite() and abs(x - y) <= CSV_TOLERANCE
                c.require(valid, f"{stale} (row {i}, {key})")
    except (csv.Error, DecimalException) as error:
        raise ValueError(stale) from error


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    c.verify()
    rows = comparison(c.Study())
    output_table("known_new", table(rows), args.check)
    if args.check:
        check_csv(rows)
    else:
        CSV.write_text(csv_text(rows))
    print("Verified" if args.check else "Wrote", CSV.relative_to(ROOT))
    print(f"\n{'Capture within 100 moves':<30}{'24 known':>9}{'36 new':>9}{'new - known':>13}  95% interval")
    for k, label in SHOWN:
        r = next(r for r in rows if r["maps"] == "all" and r["controller"] == k)
        print(f"{label:<30}{r['known_pct']:>8.1f}%{r['new_pct']:>8.1f}%{r['new_minus_known_pp']:>+13.1f}"
              f"  {r['new_minus_known_low']:+.1f} to {r['new_minus_known_high']:+.1f}")


if __name__ == "__main__":
    main()
