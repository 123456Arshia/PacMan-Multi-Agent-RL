"""Post hoc first-action return forecasts on the 36 new P5 maps.

Build _engine as in python/README.md, then run from the code/ directory:
    PYTHONPATH=build/python:python python3 scripts/paper_forecasts.py --check

The archive identifies outcomes by policy, map, seed and start index. It lacks
action IDs. Reconstruct greedy choices on CPU, check the archived float16 hybrid
probabilities and print sensitivity to small action margins. No rollout or fit.
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

import _engine
import controls_report as report
from controls_study.learner import network
from horizon_report import verify_hashes
from paper_tables import output_table
from pursuit.policy import Graph
from pursuit.rl import GAMMA, legal_mask
from pursuit.rl_train import potential

ROOT, DATA = report.ROOT, report.DATA
SPLIT = ("controls", "controls", "P5")
CRITICS = (("hybrid", "Hybrid"), ("qr", "QR-DQN"), ("flow", "Grid flow"))
RETURNS = np.r_[0., GAMMA ** np.arange(100)]
MARGIN = 1e-5  # descriptive sensitivity threshold, not a bound on CPU-GPU error


def openings(maze, starts):
    """The controls study used the first 100 of each map's 200 frozen starts."""
    engine = _engine.Layout(maze)
    graph = Graph(*engine.graph())
    rows = engine.reset(starts)
    report.require(np.array_equal(rows[:, 0], np.arange(200)), f"Start order: {maze}")
    pos = rows[:100, 1:]
    features, legal = graph.encode(pos)
    report.require(np.array_equal(legal, legal_mask(features)), f"Legal mask: {maze}")
    return torch.from_numpy(features), legal, potential(graph, pos)


def scores(z, weights, observed):
    """Sorted atoms and masses. Use the generalized inverse CDF, inclusive endpoints."""
    cdf = weights.cumsum(axis=1)
    lo, hi = (z[np.arange(len(z)), (cdf >= q).argmax(1)] for q in (.1, .9))
    # E|X-y| minus half E|X-X'|. The latter integrates F(x)(1-F(x)) between atoms.
    point = (weights * np.abs(z - observed[:, None])).sum(1)
    spread = (np.diff(z, axis=1) * (cdf * (1 - cdf))[:, :-1]).sum(1)
    return np.column_stack((hi - lo, 100 * ((lo <= observed) & (observed <= hi)), point - spread))


def forecast(model, inputs, outcomes, hybrid):
    x, legal, phi = inputs
    won, steps, saved = outcomes
    observed = RETURNS[np.where(won, steps, 0)]
    values = model(x).squeeze(-1).numpy()
    values[~legal] = -np.inf
    actions = values.argmax(1)
    top = np.partition(values, -2, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    law = model.distribution(x)[np.arange(len(x)), actions].numpy().astype(float)
    report.require(np.isfinite(law).all(), "Nonfinite return forecast")
    if hybrid:
        report.require(np.allclose(law.sum(1), 1.), "Invalid hybrid forecast")
        # Half a float16 spacing near one is 0.000244, plus CPU/GPU roundoff.
        error = np.abs(1 - law[:, 0] - saved)
        report.require(np.all(error < 0.0003), "Hybrid archive mismatch")
        order = RETURNS.argsort()
        z = np.broadcast_to(RETURNS[order], law.shape)
        weights = law[:, order] / law.sum(1, keepdims=True)
    else:
        # The potential was subtracted from the return during training.
        z = np.sort(law, axis=1) + phi[:, None]
        weights = np.full_like(z, 1 / 16)
    return np.column_stack((scores(z, weights, observed), margin))


@torch.inference_mode()
def table():
    report.verify()
    folder = ROOT / "maps/controls"
    verify_hashes(folder / "SHA256SUMS", ROOT)
    study = report.Study()
    inputs = {}
    for line in (folder / "test_set.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        maze, starts, evader = line.split()
        report.require(evader == "P5", "Unexpected opponent")
        inputs[(ROOT / maze).stem] = openings(ROOT / maze, ROOT / starts)
    names = study.maps[SPLIT]
    report.require(len(names) == len(inputs) == 36 and set(names) == inputs.keys(), "Map mismatch")
    results = defaultdict(list)
    for seed in range(10):
        saved = torch.load(DATA / f"models/seed{seed}.pt", map_location="cpu", weights_only=True)
        report.require(saved["seed"] == seed, "Seed mismatch")
        for critic, label in CRITICS:
            for span, suffix in ((1, ""), (5, "_n5")):
                arm = critic + suffix
                model = network(arm)
                model.load_state_dict(saved["states"][arm][report.LONG])
                model.eval()
                rows = study.steps[SPLIT + (f"controls/{arm}/{report.LONG}",)]
                for i, name in enumerate(names):
                    result = forecast(model, inputs[name], rows[i][seed], critic == "hybrid")
                    results[label, span].append(result)
    lines = ["% Written by scripts/paper_forecasts.py"]
    for (label, span), parts in results.items():
        all_rows = np.concatenate(parts)
        report.require(all_rows.shape == (36000, 4), "Incomplete forecast grid")
        stable = all_rows[:, 3] > MARGIN
        width, coverage, crps = all_rows[:, :3].mean(0)
        print(f"{label} {span}: {width:.6f} {coverage:.5f}% {crps:.6f}. "
              f"Excluding {(~stable).sum()} near ties: {all_rows[stable, :3].mean(0)}")
        lines.append(f"{label} & {span} & {width:.3f} & {coverage:.1f} & {crps:.3f}\\\\")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    output_table("forecasts", table(), args.check)
