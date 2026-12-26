"""Train the matched controls on CPU with validation curves, then freeze them.

Run from the repository root as python3 -m controls_study.run --mode smoke|train.
One worker handles one seed and all of its arms, so P5's tables are built once per
map and start files have a single writer. A finished arm is skipped on restart.

Batches 0-47 repeat the published schedule, exploration and replay streams. Later
batches keep exploration at its final 0.03 and add reshuffled passes over the same
24 maps. The snapshot after batch 48 is therefore a matched-budget model from the
same run as the final model after batch 192.
"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from functools import lru_cache
from time import monotonic

import numpy as np
import torch

import _encode
from flow_study.run import ARCHIVE
from pursuit import phase2 as p
from .learner import ARMS, Agent, Replay, collect

OUT = p.ROOT / "runs/controls"
PUBLISHED = 48
BATCHES = 192
EVERY = 16
VAL_STARTS = 100


def epsilon(i):
    return max(.03, .35 - .32*i/36)


def schedule(seed, batches=BATCHES):
    """Extend the archived two-pass schedule with the same generator."""
    files = [m for m, _ in p.data.layouts("train")]
    rng = np.random.default_rng([seed, 341])
    passes = -(-batches // len(files))
    return [files[i] for _ in range(passes) for i in rng.permutation(len(files))][:batches]


def start_file(out, maze, seed, batch, block):
    """Archived start streams for the published batches, new IDs beyond them."""
    if batch < PUBLISHED:
        return p.start_batch(maze, seed, batch, phase2_dir=out, block=block)
    name = f"controls-{maze.stem}-seed{seed}-batch{batch}-block{block}"
    dest = out/"starts"/f"{name}.txt"
    if not dest.exists():
        tmp = dest.with_suffix(".tmp")
        subprocess.run([p.ROOT/"build/imit/src/app/pm_starts", "--map", maze, "--stream", name,
                        "--count", "32", "--out", tmp, "--force"],
                       check=True, stdout=subprocess.DEVNULL)
        # The ID keys P5's tie stream. Stay clear of the published range.
        offset = 10_000_000 + ((seed*BATCHES + batch)*128 + block)*32
        lines = []
        for line in tmp.read_text().splitlines():
            if line and not line.startswith("#"):
                i, rest = line.split(" ", 1)
                line = f"{int(i)+offset} {rest}"
            lines.append(line)
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(dest)
    return dest


@lru_cache(maxsize=None)
def environment(maze):
    engine = p._engine.Layout(maze)
    return engine, _encode.Encoder(p.Graph(*engine.graph()))


def rollout(engine, graph, starts, model, limit=None):
    """Greedy play. Return captured flags, lengths and the first chosen scores."""
    active = engine.reset(starts)
    if limit is not None and limit < len(active):
        engine.restrict_batch(limit)
        active = active[:limit]
    n = len(active)
    if not np.array_equal(active[:, 0], np.arange(n)):
        raise ValueError("Expected consecutive start IDs")
    won = np.zeros(n, bool)
    steps = np.zeros(n, np.int64)
    while len(active):
        x, legal = graph.encode(active[:, 1:])
        with torch.no_grad():
            scores = model(torch.from_numpy(x)).squeeze(-1).numpy().copy()
        scores[~legal] = -np.inf
        steps[active[:, 0]] += 1
        active, wins, _ = engine.step(scores.argmax(1).astype(np.int32))
        won[wins] = True
    return won, steps


def train_one(out, seed, arm, teacher, validation, batches):
    torch.manual_seed(seed)
    agent = Agent(arm, teacher)
    replay = Replay(nstep=agent.arm.span)
    samples = np.random.default_rng([seed, 712])
    log, curve, states = [], [], {}

    def validate(done):
        for maze, starts, engine, graph in validation:
            won, steps = rollout(engine, graph, starts, agent.online, VAL_STARTS)
            curve.append(dict(seed=seed, arm=arm, batches=done, map=maze.stem,
                              episodes=len(won), captures=int(won.sum()), steps=int(steps.sum())))

    validate(0)
    for i, maze in enumerate(schedule(seed)[:batches]):
        engine, graph = environment(maze)
        rng = np.random.default_rng([seed, i, 151])
        target = (i+1)*p.TRANSITIONS
        block = wins = 0
        while replay.total < target:
            wins += collect(engine, graph, start_file(out, maze, seed, i, block), agent.online,
                            replay, epsilon(i), rng, max_steps=target-replay.total)
            block += 1
        losses = torch.stack([agent.update(replay.sample(samples)) for _ in range(40)])
        if replay.total != target or agent.updates != 40*(i+1) or not torch.isfinite(losses).all():
            raise ValueError(f"Invalid training for {arm}, seed {seed}, batch {i}")
        log.append(dict(seed=seed, arm=arm, batch=i, map=maze.stem, epsilon=epsilon(i),
                        blocks=block, captures=wins, transitions=p.TRANSITIONS, updates=40,
                        loss=losses.mean().item()))
        if (i+1) % EVERY == 0 or i+1 == batches:
            validate(i+1)
        if i+1 in (PUBLISHED, batches):
            states[i+1] = {k: v.clone() for k, v in agent.online.state_dict().items()}
    return log, curve, states


def train_seed(task):
    out, seed, arms, batches = task
    teacher = p.read_model(ARCHIVE, seed, "gnn_il")
    validation = [(maze, starts, *environment(maze)) for maze, starts in p.data.layouts("val")]
    begin = monotonic()
    for arm in arms:
        path = out/"models"/f"{arm}_s{seed}.pt"
        if path.exists():
            continue
        log, curve, states = train_one(out, seed, arm, teacher, validation, batches)
        p.write_csv(out/"train"/f"{arm}_s{seed}.csv", log)
        p.write_csv(out/"curves"/f"{arm}_s{seed}.csv", curve)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(seed=seed, arm=arm, states=states), tmp)
        tmp.replace(path)
        last = [r for r in curve if r["batches"] == batches]
        print(f"seed {seed} {arm:<15} validation {sum(r['captures'] for r in last):>3}"
              f"/{sum(r['episodes'] for r in last)} · {monotonic()-begin:.0f}s", flush=True)
    return f"seed {seed} trained"


def signature(seeds, batches):
    files = [p.ROOT/"results/controls/PROTOCOL.md", p.ROOT/"maps/controls/SHA256SUMS",
             p.ROOT/"maps/e3/imit_train_set.txt", p.ROOT/"maps/e3/val_set.txt",
             *(p.ROOT/"python/controls_study"/n for n in ("learner.py", "run.py", "_encode.pyx", "features.hpp")),
             *sorted((p.ROOT/"python/horizon_study").glob("*.py")),
             *sorted((p.ROOT/"python/flow_study").glob("model.py")),
             *(p.ROOT/"python/pursuit"/n for n in ("gnn.py", "rl.py", "rl_train.py", "policy.py",
                                                   "phase2.py", "_engine.pyx")),
             *sorted((p.ROOT/"src/sim").glob("*.*")), *sorted((p.ROOT/"src/exact").glob("*.*")),
             *(ARCHIVE/"models"/f"gnn_il_s{s}.pt" for s in seeds)]
    return dict(seeds=list(seeds), arms={k: vars(v) for k, v in ARMS.items()}, batches=batches,
                published_batches=PUBLISHED, transitions_per_batch=p.TRANSITIONS,
                updates_per_batch=40, validation_starts=VAL_STARTS, device="cpu",
                torch=torch.__version__, numpy=np.__version__, machine=platform.machine(),
                system=platform.system(), python=platform.python_version(),
                source={str(f.relative_to(p.ROOT)): p.digest(f) for f in files})


def freeze(out, seeds, batches):
    names = [f"{a}_s{s}" for s in seeds for a in ARMS]
    files = [out/"run.json"]
    for name in names:
        files += [out/"models"/f"{name}.pt", out/"train"/f"{name}.csv", out/"curves"/f"{name}.csv"]
        with (out/"train"/f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != batches or any(int(r["transitions"]) != p.TRANSITIONS for r in rows):
            raise ValueError(f"Incomplete training log {name}")
    hashes = {str(f.relative_to(out)): p.digest(f) for f in files}
    path = out/"frozen.json"
    if path.exists() and json.loads(path.read_text()) != hashes:
        raise ValueError("Frozen training artifacts changed")
    p.write_json(path, hashes)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(out, seed, arm, batches):
    from .learner import network
    obj = torch.load(out/"models"/f"{arm}_s{seed}.pt", map_location="cpu", weights_only=True)
    if (obj["seed"], obj["arm"]) != (seed, arm):
        raise ValueError("Mismatched checkpoint")
    model = network(arm)
    model.load_state_dict(obj["states"][batches])
    return model.eval()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("smoke", "train"), default="train")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    p.init_worker()
    smoke = args.mode == "smoke"
    out = OUT.with_name("controls_smoke") if smoke else OUT
    seeds, batches = ((0,), 2) if smoke else (p.SEEDS, BATCHES)
    for part in ("models", "train", "curves", "starts"):
        (out/part).mkdir(parents=True, exist_ok=True)
    info = signature(seeds, batches)
    path = out/"run.json"
    if path.exists() and json.loads(path.read_text()) != info:
        raise ValueError(f"Run inputs changed. Move {out} before restarting.")
    p.write_json(path, info)
    tasks = [(out, s, tuple(ARMS), batches) for s in seeds]
    if len(tasks) == 1:
        print(train_seed(tasks[0]))
    else:
        p.parallel(train_seed, tasks, args.jobs)
    print("Frozen", len(seeds)*len(ARMS), "runs", freeze(out, seeds, batches))


if __name__ == "__main__":
    main()
