"""Paired validation by default. Explicit --benchmark for frozen policies only."""
import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

import _engine
from .data import ROOT, RUN, CACHE, layouts, read_samples, prepare
from .policy import Graph, Controller, PENALTY
from .train import SEEDS, load, examples

VARIANTS = {"greedy": 0.0, "repeat": PENALTY}


def reference_rows(name, split):
    filename = "refs" if name == "G4" else name
    maps = {m.stem for m, _ in layouts(split)}
    n = 200 if split == "val" else 500
    with (ROOT / "results/imit/episodes" / f"{filename}.{split}.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["policy"] == name and
                r["opponent"] == "P5" and r["split"] == split and r["map"] in maps]
    if (len(rows) != len(maps) or {r["map"] for r in rows} != maps
            or any(int(r["episodes"]) != n for r in rows)):
        raise ValueError(f"Invalid {split} comparison for {name}")
    return {r["map"]: r for r in rows}


def reset(engine, starts):
    active = engine.reset(starts)
    if not np.array_equal(np.sort(active[:, 0]), np.arange(len(active))):
        raise ValueError("Expected consecutive benchmark start IDs")
    return active


def verify_g4(engine, starts, expected):
    active = reset(engine, starts)
    if len(active) != int(expected["episodes"]):
        raise ValueError("Wrong number of starts")
    wins = decisions = 0
    while len(active):
        decisions += len(active)
        active, captured, _ = engine.step(None)
        wins += len(captured)
    if (wins, decisions) != (int(expected["captures"]), int(expected["onpolicy_steps"])):
        raise RuntimeError(f"G4 mismatch for {starts}: {wins} captures in {decisions} steps")
    return wins, decisions


@torch.inference_mode()
def fixed_scores(graph, records, models):
    out = defaultdict(int)
    for features, regrets in examples(graph, records):
        for seed, model in models.items():
            logits = model(features).squeeze(-1).masked_fill(regrets == 255, -torch.inf)
            out[seed] += int((regrets.gather(1, logits.argmax(1, keepdim=True)) == 0).sum())
    return out


def play(engine, starts, control):
    """Commit all simultaneous actions before requesting any oracle diagnostics."""
    active = reset(engine, starts)
    n = len(active)
    captured = np.zeros(n, dtype=np.int32)
    history = []
    for step in range(1, 101):
        moves, repeated, changed = control.choose(active)
        history.append(np.column_stack((active, np.full(len(active), step, dtype=np.int32),
                                        moves, repeated, changed)))
        active, wins, losses = engine.step(moves)
        captured[wins] = 1
        if losses and step != 100:
            raise RuntimeError("Unexpected early timeout")
        if not len(active):
            break
    if len(active):
        raise RuntimeError("Episodes did not end at the horizon")
    trace = np.concatenate(history)
    ids, step, moves, repeated, changed = trace[:, [0, 4, 5, 6, 7]].T
    times, masks = engine.audit(CACHE, trace[:, 1:4]).T
    if np.any(masks == 0):
        raise RuntimeError("Cannot score an unforced state as a suboptimal decision")
    valid = (masks >> moves) & 1

    def per_start(values):
        return np.bincount(ids, weights=values, minlength=n).astype(int)

    lengths = np.bincount(ids, minlength=n)
    optimal = per_start(valid)
    revisits, switches = per_start(repeated), per_start(changed)
    first_error = np.full(n, 101)
    np.minimum.at(first_error, ids[valid == 0], step[valid == 0])
    if np.any(lengths[captured == 0] != 100):
        raise RuntimeError("Incomplete episode")
    first_times = dict(zip(ids[step == 1], times[step == 1]))
    return [dict(start_id=i, captured=captured[i], steps=lengths[i], optimal=optimal[i],
                 initial_T=first_times[i], first_error=first_error[i] if first_error[i] <= 100 else "",
                 revisits=revisits[i], switches=switches[i]) for i in range(n)]


def save(name, rows):
    path = RUN / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


ARCHIVE = ROOT / "results/graph_policy"


def frozen_models():
    for manifest, base in [("policy.sha256", ROOT), ("models.sha256", ARCHIVE)]:
        lines = (ARCHIVE / manifest).read_text().splitlines()
        if len(lines) != (1 if manifest == "policy.sha256" else len(SEEDS)):
            raise ValueError(f"Incomplete {manifest}")
        for line in lines:
            digest, name = line.split()
            if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen file changed: {name}")
    return ARCHIVE / "models"


def evaluate_map(task):
    split, maze, starts, reference, weights = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models = {s: load(s, weights) for s in SEEDS}
    engine = _engine.Layout(maze)
    graph = Graph(*engine.graph())
    wins, steps = verify_g4(engine, starts, reference)
    n = int(reference["episodes"])
    checks = [dict(map=maze.stem, captures=wins, episodes=n, steps=steps)]
    print(f"{maze.stem} G4 verified: {wins}/{n} in {steps} steps", flush=True)
    records = read_samples(maze, starts, split)
    scores = fixed_scores(graph, records, models)
    audit = engine.audit(CACHE, records["pos"].astype(np.int32))
    if not np.array_equal(audit, np.column_stack((records["T"], records["optimal"]))):
        raise RuntimeError("Offline and online oracle labels disagree")
    episodes, states = [], []
    for seed, model in models.items():
        states.append(dict(map=maze.stem, seed=seed, optimal=scores[seed], states=len(records)))
        for variant, penalty in VARIANTS.items():
            if split == "test" and variant != "repeat":
                continue
            rows = play(engine, starts, Controller(graph, model, penalty))
            episodes.extend(dict(map=maze.stem, seed=seed, policy=variant, **r) for r in rows)
            wins = sum(r["captured"] for r in rows)
            print(f"{maze.stem} {variant} s{seed} fixed={scores[seed]/len(records):.3f} "
                  f"captures={wins}/{n}", flush=True)
    return episodes, states, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="Frozen test comparison only")
    parser.add_argument("--saved", action="store_true", help="Use archived models for validation")
    args = parser.parse_args()
    split = "test" if args.benchmark else "val"
    prefix = "test_" if args.benchmark else ""
    weights = frozen_models() if args.benchmark or args.saved else RUN
    prepare((split,))
    reference = reference_rows("G4", split)
    tasks = [(split, m, f, reference[m.stem], weights) for m, f in layouts(split)]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(evaluate_map, tasks))
    for name, tables in zip(("episodes", "fixed", "g4"), zip(*results)):
        save(prefix + name + ".csv", [row for table in tables for row in table])


if __name__ == "__main__":
    main()
