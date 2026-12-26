"""Compare greedy start-state predictions to empirical discounted capture returns."""
import argparse
import csv
import io
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
GAMMA = .99


def forecasts(model, graph, positions):
    # Local imports keep the archived report runnable without Torch or the simulator.
    import numpy as np
    import torch
    from .rl_train import potential
    from .rl import GAMMA as discount
    if discount != GAMMA:
        raise ValueError("Unexpected reward discount")
    features, legal = graph.encode(positions)
    with torch.inference_mode():
        z = model.distribution(torch.from_numpy(features))
        choices = z.mean(-1).masked_fill(~torch.from_numpy(legal), -torch.inf).argmax(1)
        selected = z[torch.arange(len(z)), choices].numpy()
    # Shaping adds -Phi(start) to the complete discounted return.
    return selected + potential(graph, positions)[:, None]


def annotate(rows, prediction=None):
    for r in rows:
        r.update(start_mean="", quantile_score="", crossing_pairs="")
        if prediction is None:
            continue
        values = prediction[r["start_id"]].tolist()
        r["start_mean"] = f"{mean(values):.9g}"
        if len(values) == 1:
            continue
        realized = r["captured"] * GAMMA ** (r["steps"]-1)
        # Twice the mean pinball loss across the 16 midpoint quantiles.
        score = 2*mean(((i+.5)/len(values) - (realized < q))*(realized-q)
                       for i, q in enumerate(values))
        r["quantile_score"] = f"{score:.9g}"
        r["crossing_pairs"] = sum(b < a for a, b in zip(values, values[1:]))


def report(path, split):
    groups = defaultdict(list)
    with (path / f"{split}_episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["policy"] in ("dqn", "qr", "warm_qr"):
                groups[r["policy"]].append(r)
    for name in ("dqn", "qr", "warm_qr"):
        rows = groups[name]
        if len(rows) != (6000 if split == "val" else 37500):
            raise ValueError(f"Incomplete {name} {split}")
        actual = [int(r["captured"]) * GAMMA ** (int(r["steps"])-1) for r in rows]
        pred = [float(r["start_mean"]) for r in rows]
        if not all(math.isfinite(v) for v in pred):
            raise ValueError("Nonfinite return predictions")
        summary = dict(split=split, policy=name, n=len(rows), predicted_mean=mean(pred),
                       realized_mean=mean(actual),
                       rmse=math.sqrt(mean((v-r)**2 for v, r in zip(pred, actual))),
                       quantile_score="", crossing_pair_pct="")
        if name != "dqn":
            scores = [float(r["quantile_score"]) for r in rows]
            crossings = [int(r["crossing_pairs"]) for r in rows]
            if not (all(math.isfinite(v) and v >= 0 for v in scores)
                    and all(0 <= k <= 15 for k in crossings)):
                raise ValueError("Invalid quantile diagnostics")
            summary.update(quantile_score=mean(scores), crossing_pair_pct=100*mean(crossings)/15)
        yield summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "results/four_way")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = [r for split in ("val", "test") for r in report(args.dir, split)]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: f"{v:.7f}" if isinstance(v, float) else v for k, v in row.items()})
    path = args.dir / "returns.csv"
    if args.check:
        if path.read_text() != stream.getvalue():
            raise ValueError("Return diagnostics differ")
    else:
        path.write_text(stream.getvalue())
    print(stream.getvalue(), end="")
