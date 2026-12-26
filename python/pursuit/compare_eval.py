"""Compare IL, Double DQN, QR-DQN and IL-initialized QR-DQN on identical starts.

An extra greedy IL control isolates the effect of the episode-memory penalty.
Run with python3 -m pursuit.compare_eval --split val (or --split test).
"""
import argparse
import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import _engine
from .data import CACHE, ROOT, layouts, prepare, read_samples
from .evaluate import ARCHIVE, fixed_scores, frozen_models, play, reference_rows, verify_g4
from .policy import Controller, Graph, PENALTY
from .returns import annotate, forecasts
from .train import SEEDS, load

OUT = ROOT / "runs/four_way"
RL = ("dqn", "qr", "warm_qr")
POLICIES = ("il", "il_greedy", *RL)


class CachedGraph:
    """Memoize graph features only. Neural inference still uses the full active batch."""

    def __init__(self, graph):
        self.graph = graph
        self.cache = {}

    def encode(self, positions):
        # Positions contain ordered (p, a, b) indices, independent of episode ID.
        n = len(self.graph.neighbors)
        p, a, b = positions.astype(np.int64, copy=False).T
        keys = ((p*n + a)*n + b).tolist()
        if len(self.cache) + len(keys) > 16384:
            self.cache.clear()
        missing = [i for i, k in enumerate(keys) if k not in self.cache]
        if missing:
            features, legal = self.graph.encode(positions[missing])
            for i, x, mask in zip(missing, features, legal):
                self.cache[keys[i]] = x, mask
        x, legal = zip(*(self.cache[k] for k in keys))
        return np.stack(x), np.stack(legal)


def archived_il(split):
    """Match every replayed start to the earlier run, including the greedy validation arm."""
    rows = defaultdict(dict)
    with (ARCHIVE / f"{split}_episodes.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            policy = {"repeat": "il", "greedy": "il_greedy"}[r["policy"]]
            key = policy, int(r["seed"]), int(r["start_id"])
            layout = rows[r["map"]]
            if key in layout:
                raise ValueError(f"Duplicate archived IL start in {r['map']}: {key}")
            layout[key] = int(r["captured"]), int(r["steps"])
    return rows


def evaluate_map(task):
    from .rl import load_policy

    split, maze, starts, reference, expected, model_dir = task
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    engine = _engine.Layout(maze)
    graph = Graph(*engine.graph())
    wins, steps = verify_g4(engine, starts, reference)
    n = int(reference["episodes"])
    g4 = [dict(map=maze.stem, captures=wins, episodes=n, steps=steps)]

    # The two IL variants share weights. Neither has any history on fixed states.
    il_dir = frozen_models()
    models = {("il", s): load(s, il_dir) for s in SEEDS}
    models.update({(method, s): load_policy(method, s, model_dir).eval()
                   for method in RL for s in SEEDS})
    records = read_samples(maze, starts, split)
    scores = fixed_scores(graph, records, models)
    audit = engine.audit(CACHE, records["pos"].astype(np.int32))
    if not np.array_equal(audit, np.column_stack((records["T"], records["optimal"]))):
        raise RuntimeError(f"Oracle mismatch on {maze.stem}")

    cached = CachedGraph(graph)
    initial = engine.reset(starts)
    if not np.array_equal(initial[:, 0], np.arange(n)):
        raise ValueError("Forecasts require ordered start IDs")
    episodes, fixed = [], []
    counts = dict.fromkeys(POLICIES, 0)
    for seed in SEEDS:
        for policy in POLICIES:
            key = ("il" if policy == "il_greedy" else policy, seed)
            meta = dict(map=maze.stem, seed=seed, policy=policy)
            fixed.append(dict(**meta, optimal=scores[key], states=len(records)))
            penalty = PENALTY if policy == "il" else 0.0
            prediction = forecasts(models[key], graph, initial[:, 1:]) if policy in RL else None
            rows = play(engine, starts, Controller(cached, models[key], penalty))
            annotate(rows, prediction)
            if policy == "il" or (policy == "il_greedy" and split == "val"):
                for r in rows:
                    replay = policy, seed, r["start_id"]
                    if expected.pop(replay, None) != (r["captured"], r["steps"]):
                        raise RuntimeError(f"IL replay mismatch on {maze.stem}: {replay}")
            episodes.extend(dict(**meta, **r) for r in rows)
            counts[policy] += sum(r["captured"] for r in rows)
    if expected or len(episodes) != n * len(SEEDS) * len(POLICIES):
        raise RuntimeError(f"Incomplete replay on {maze.stem}")
    rates = "  ".join(f"{k} {v/(len(SEEDS)*n):.1%}" for k, v in counts.items())
    print(f"{split} {maze.stem}  G4 {wins/n:.1%}  {rates}", flush=True)
    return episodes, fixed, g4


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_hashes(model_dir):
    return {f"models/{method}_s{s}.pt": sha256(model_dir / f"{method}_s{s}.pt")
            for method in RL for s in SEEDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--models", type=Path, default=OUT / "models")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    split = args.split
    model_dir = args.models.resolve()
    hashes = checkpoint_hashes(model_dir)
    frozen_models()
    prepare((split,))
    refs, replay = reference_rows("G4", split), archived_il(split)
    if set(replay) != set(refs):
        raise ValueError("The IL and G4 archives cover different layouts")
    tasks = [(split, m, f, refs[m.stem], replay[m.stem], model_dir) for m, f in layouts(split)]

    # Never mix partial outputs into an earlier run. Publish the digest manifest last.
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        paths = [Path(tmp) / f"{split}_{k}.csv" for k in ("episodes", "fixed", "g4")]
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
            for i, tables in enumerate(pool.map(evaluate_map, tasks)):
                for path, table in zip(paths, tables):
                    with path.open("a", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
                        if i == 0:
                            writer.writeheader()
                        writer.writerows(table)
        if hashes != checkpoint_hashes(model_dir):
            raise RuntimeError("RL checkpoints changed during evaluation")
        frozen_models()
        hashes.update({p.name: sha256(p) for p in paths})
        manifest = Path(tmp) / f"{split}.sha256"
        manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
        for p in (*paths, manifest):
            p.replace(OUT / p.name)
    print(f"Verified IL and G4 replay across {len(tasks)} {split} layouts. Saved to {OUT}")


if __name__ == "__main__":
    main()
