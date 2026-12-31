"""Compare teacher and hybrid wins by turn in the original 100-turn games."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

import controls_report as report

OUTPUT = Path(__file__).resolve().parents[2] / "results/capture_timing.csv"
SPLIT = ("controls", "controls", "P5")
POLICIES = ("teacher/greedy/0", "controls/hybrid_n5/192")


def read_policy(study, name):
    games = study.steps[SPLIT + (name,)]
    captured, moves = (np.array([[cell[i] for cell in row] for row in games]) for i in (0, 1))
    if (captured.shape != (36, 10, 100) or captured.shape != moves.shape
            or not np.isin(captured, (0, 1)).all()
            or not ((moves >= 1) & (moves <= 100)).all()
            or not (moves[captured == 0] == 100).all()):
        raise ValueError(f"Unexpected outcome or duration in {name}")
    return captured.astype(bool), moves


def comparison(study):
    games = [read_policy(study, name) for name in POLICIES]
    # Keep the same map, seed and start across methods. A 100-turn game can be
    # a win or a timeout. Duration alone does not identify the outcome.
    for turn in (25, 50, 75, 100):
        teacher, hybrid = [won & (moves <= turn) for won, moves in games]
        diff = report.contrast(100 * hybrid.mean(axis=2), 100 * teacher.mean(axis=2))
        yield dict(turn=turn, pairs=teacher.size, teacher_wins=teacher.sum(),
                   hybrid_wins=hybrid.sum(), teacher_pct=f"{100*teacher.mean():.3f}",
                   hybrid_pct=f"{100*hybrid.mean():.3f}", hybrid_only=(hybrid & ~teacher).sum(),
                   teacher_only=(teacher & ~hybrid).sum(), delta_pp=f"{diff['delta_pp']:.3f}",
                   low_pp=f"{diff['low_pp']:.3f}", high_pp=f"{diff['high_pp']:.3f}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify the public table without writing")
    args = cli.parse_args()
    rows = list(comparison(report.Study()))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text() != buf.getvalue():
            raise SystemExit("Capture timing differs from the saved games.")
    else:
        OUTPUT.write_text(buf.getvalue())
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    main()
