"""Probe the benchmark's frozen primary hybrid at its original opening positions.

After building the Python engine, run from the code/ directory with
PYTHONPATH=build/python:python python3.11 -B scripts/paper_clock.py

This is a counterfactual input check. No games are played with a shorter deadline.
The first comparison holds the original action fixed. The second allows a new
greedy choice, which depends on the timing mask as well as the clock feature.
"""
import argparse
import json

import numpy as np
import torch

from horizon_study.run import BASE, SPLIT, layouts, p, read
from horizon_report import verify_hashes
from pursuit.rl_train import environment


def openings():
    """Load the same 200 starts per map and the encoder used by the benchmark."""
    verify_hashes(SPLIT / "SHA256SUMS", p.ROOT)
    for maze, starts in layouts(False):
        engine, graph = environment(maze)
        active = engine.reset(starts)
        if not np.array_equal(active[:, 0], np.arange(200)):
            raise ValueError(f"Unexpected start IDs: {starts}")
        evader, a, b = active[:, 1:].T
        nearest = np.minimum(graph.distance[evader, a], graph.distance[evader, b])
        if nearest.min() < 8:
            raise ValueError(f"Unexpected opening distance: {maze}")
        x, legal = graph.encode(active[:, 1:])
        yield torch.from_numpy(x), torch.from_numpy(legal), int(nearest.min())


def forecast(model, x, legal, remaining):
    left = torch.full((len(x),), remaining, dtype=torch.long)
    logits = model.logits(x, left)
    if remaining == 1 and not torch.all(logits[..., 1:].softmax(-1)[..., 0] == 1):
        raise ValueError("Conditional capture mass beyond the one remaining move")
    scores = model.expected(logits).squeeze(-1).masked_fill(~legal, -torch.inf)
    return logits[..., 0].sigmoid(), scores.argmax(1)


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="compare with the reported percentages")
    args = cli.parse_args()
    torch.set_num_threads(1)
    frozen = json.loads((BASE / "frozen.json").read_text())
    models = []
    for seed in range(10):
        name = f"models/horizon_il_s{seed}.pt"
        if p.digest(BASE / name) != frozen[name]:
            raise ValueError(f"Changed checkpoint: {name}")
        models.append(read(BASE, seed, "horizon_il"))

    rows = torch.arange(200)
    results, minima = [], []
    for x, legal, minimum in openings():
        minima.append(minimum)
        for model in models:
            full, original = forecast(model, x, legal, 100)
            short, revised = forecast(model, x, legal, 1)
            results.append(torch.stack((full[rows, original], short[rows, original],
                                        short[rows, revised], original != revised)))
    full, fixed, greedy, changed = torch.cat(results, dim=1).double()
    if len(full) != 24000 or not torch.isfinite(full + fixed + greedy).all():
        raise ValueError("Expected 24,000 finite forecast comparisons")
    if args.check and not np.allclose([float(full.mean()), float(fixed.mean())],
                                      [.9146, .8903], atol=.00005, rtol=0):
        raise ValueError("Fixed-action clock forecasts differ from the paper")
    print(f"CPU PyTorch {torch.__version__}, {len(minima)} maps, {len(models)} seeds")
    print(f"Minimum opening path distance: {min(minima)} edges. One-move capture is impossible.")
    print(f"100 moves, greedy: {full.mean():.6%}")
    print(f"1 move, original action: {fixed.mean():.6%}")
    print(f"Mean absolute change, fixed action: {100 * (fixed - full).abs().mean():.6f} pp")
    print(f"1 move, greedy: {greedy.mean():.6%}")
    print(f"Changed actions: {int(changed.sum())}/{len(full)} ({changed.mean():.4%})")


if __name__ == "__main__":
    main()
