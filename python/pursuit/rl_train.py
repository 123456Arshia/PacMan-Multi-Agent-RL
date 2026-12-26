"""On-policy environment collection and off-policy updates. No oracle calls."""
import argparse
import csv
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np
import torch

import _engine
from .data import ROOT, layouts
from .evaluate import frozen_models
from .policy import Graph
from .rl import FEATURES, GAMMA, METHODS, Learner
from .train import SEEDS, load

OUT = ROOT / "runs/four_way"
N_STARTS = 32
PASSES = 2


class Replay:
    def __init__(self, capacity=16384):
        self.x = np.empty((capacity, 16, FEATURES), np.float32)
        self.nxt = np.empty_like(self.x)
        self.action = np.empty(capacity, np.int64)
        self.reward = np.empty(capacity, np.float32)
        self.done = np.empty(capacity, bool)
        self.total = 0

    def insert(self, x, actions, nxt, reward, done):
        idx = (self.total + np.arange(len(x))) % len(self.x)
        self.x[idx], self.nxt[idx] = x, nxt
        self.action[idx], self.reward[idx], self.done[idx] = actions, reward, done
        self.total += len(x)

    def sample(self, rng, size=128):
        idx = rng.integers(0, min(self.total, len(self.x)), size=size)
        return (torch.from_numpy(arr[idx]) for arr in
                (self.x, self.action, self.nxt, self.reward, self.done))


def potential(graph, positions):
    p, a, b = positions.T
    d = graph.distance
    near = np.minimum(d[p, a], d[p, b])
    far = np.maximum(d[p, a], d[p, b])
    safe = (d[p] < np.minimum(d[a], d[b])).sum(1)
    return (0.25*np.exp(-near/8) + 0.15*np.exp(-far/16) + 0.35*np.exp(-safe/35)).astype(np.float32)


def collect(engine, graph, starts, model, replay, epsilon, rng, *, max_steps=None):
    """One vectorized batch. Keep successor features aligned after completed IDs drop out."""
    active = engine.reset(starts)
    if len(active) != N_STARTS or not np.all(np.diff(active[:, 0]) > 0):
        raise ValueError("Wrong start count or order")
    x, legal = graph.encode(active[:, 1:])
    phi = potential(graph, active[:, 1:])
    captures = 0
    while len(active):
        if max_steps is not None:
            if max_steps <= 0:
                break
            if len(active) > max_steps:
                engine.restrict_batch(max_steps)
                active, x, legal, phi = (v[:max_steps] for v in (active, x, legal, phi))
            max_steps -= len(active)
        with torch.no_grad():
            scores = model(torch.from_numpy(x)).squeeze(-1).numpy()
        # Argmax over random independent uniforms is uniform on the legal set.
        choose_random = rng.random(len(x)) < epsilon
        random_scores = rng.random(legal.shape)
        scores[choose_random] = random_scores[choose_random]
        scores[~legal] = -np.inf
        moves = scores.argmax(1).astype(np.int32)
        following, won, lost = engine.step(moves)
        captures += len(won)
        nxt = np.zeros_like(x)
        done = np.ones(len(x), dtype=bool)
        reward = -phi
        if won:
            reward[np.searchsorted(active[:, 0], won)] += 1.0
        if len(following):
            idx = np.searchsorted(active[:, 0], following[:, 0])
            features, legal = graph.encode(following[:, 1:])
            phi = potential(graph, following[:, 1:])
            done[idx] = False
            nxt[idx] = features
            reward[idx] += GAMMA * phi
        if done.sum() != len(won) + len(lost):
            raise RuntimeError("Inconsistent terminal flags")
        replay.insert(x, moves, nxt, reward, done)
        active = following
        if len(active):
            x = features
    return captures


def start_batch(maze, seed, batch, *, phase2_dir=None, block=0):
    # Training-only stream. The start ID also keys the P5 tie stream in the simulator.
    key = f"four-way-{maze.stem}-seed{seed}-batch{batch}"
    offset = 1_000_000 + (seed*48 + batch)*N_STARTS
    if phase2_dir is not None:
        key = f"phase2-{maze.stem}-seed{seed}-batch{batch}-block{block}"
        offset = 2_000_000 + ((seed*48 + batch)*128 + block)*N_STARTS
    dest = (phase2_dir or OUT) / "starts" / f"{key}.txt"
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        subprocess.run([ROOT/"build/imit/src/app/pm_starts", "--map", maze,
                        "--stream", key, "--count", str(N_STARTS), "--out", tmp, "--force"],
                       check=True, stdout=subprocess.DEVNULL)
        lines = []
        for line in tmp.read_text().splitlines():
            if line and not line.startswith("#"):
                i, rest = line.split(" ", 1)
                line = f"{int(i)+offset} {rest}"
            lines.append(line)
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(dest)
    return dest


@lru_cache(maxsize=24)
def environment(maze):
    engine = _engine.Layout(maze)
    return engine, Graph(*engine.graph())


def train_seed(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    teacher = load(seed, frozen_models())
    learners, buffers, streams = {}, {}, {}
    for name in METHODS:
        torch.manual_seed(seed)
        learners[name] = Learner(name, teacher if name == "warm_qr" else None)
        buffers[name] = Replay()
        streams[name] = np.random.default_rng([seed, 712])
    files = [m for m, _ in layouts("train")]
    shuffle = np.random.default_rng([seed, 341])
    schedule = [files[i] for _ in range(PASSES) for i in shuffle.permutation(len(files))]
    log = OUT / f"train_s{seed}.csv"
    with log.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed","method","batch","map","epsilon","episodes","captures",
                         "transitions","updates","mean_loss"])
        for i, maze in enumerate(schedule):
            starts = start_batch(maze, seed, i)
            engine, graph = environment(maze)
            epsilon = max(0.03, 0.35 - 0.32*i/(0.75*len(schedule)))
            results = []
            for name, learner in learners.items():
                replay = buffers[name]
                before = replay.total
                wins = collect(engine, graph, starts, learner.online, replay, epsilon,
                               np.random.default_rng([seed, i, 151]))
                n = replay.total // 64 - learner.updates
                losses = [learner.update(*replay.sample(streams[name])) for _ in range(n)]
                writer.writerow([seed, name, i, maze.stem, epsilon, N_STARTS, wins,
                                 replay.total-before, n, float(np.mean(losses)) if losses else 0])
                results.append(f"{name}={wins}")
            f.flush()
            print(f"s{seed} {i+1}/{len(schedule)} {maze.stem} {' '.join(results)}", flush=True)
    for name, learner in learners.items():
        path = OUT / "models" / f"{name}_s{seed}.pt"
        torch.save(dict(seed=seed, method=name, episodes=len(schedule)*N_STARTS,
                        updates=learner.updates, transitions=buffers[name].total,
                        state=learner.online.state_dict()), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    (OUT / "starts").mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        list(pool.map(train_seed, SEEDS))
