"""Play frozen models against P5 and other evaders. Greedy, CPU, no oracle queries. fleet.py is the GPU version.

  --suite published   archived horizon models, teachers and G4 on the 12 horizon maps
                      against P5, P5eta:0.05/0.1/0.25, P1 and P3
  --suite controls    matched arms at both budgets on the 36 new maps and the 12
                      horizon maps against P5, and at the long budget against
                      P5eta:0.1 and P3 on the new maps
  --suite validation  first-move forecasts of every hybrid on the validation maps,
                      used only to fit the recalibration

Each task is one map and one evader. Results go to runs/controls/eval as npz files:
steps (uint8), captured (bool) and forecast (float32, hybrids only), indexed by
[model, start]. A finished task is skipped on restart.
"""
import argparse
import json
from functools import lru_cache
from time import monotonic

import numpy as np
import torch

import _arena
import _encode
import _engine
from flow_study.run import ARCHIVE
from horizon_study.learner import OPTIONS, POLICIES
from horizon_study.run import BASE, layouts, read
from pursuit import phase2 as p
from .learner import ARMS
from .run import BATCHES, OUT, PUBLISHED, load

NOISY = ("P5eta:0.05", "P5eta:0.1", "P5eta:0.25", "P1", "P3")


def split(name):
    if name == "horizon":
        return layouts(False), 200
    if name == "validation":
        return p.data.layouts("val"), 200
    rows = []
    for line in (p.ROOT/"maps/controls/test_set.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            maze, starts, evader = line.split()
            if evader != "P5":
                raise ValueError("Unexpected opponent")
            rows.append((p.ROOT/maze, p.ROOT/starts))
    if len({m.stem for m, _ in rows}) != 36:
        raise ValueError("Expected 36 maps")
    return rows, 100


def roster(suite, evader):
    """Names in a fixed order: source/arm/budget/seed."""
    teachers = [f"teacher/{kind}/0/{s}" for kind in ("greedy", "repeat") for s in p.SEEDS]
    archived = [f"horizon/{k}/{PUBLISHED}/{s}" for k in POLICIES for s in p.SEEDS]
    budgets = (PUBLISHED, BATCHES) if evader == "P5" else (BATCHES,)
    matched = [f"controls/{a}/{b}/{s}" for a in ARMS for b in budgets for s in p.SEEDS]
    if suite == "published":
        return archived + teachers
    if suite == "validation":
        return ([n for n in archived if n.split("/")[1] in OPTIONS]
                + [n for n in matched if n.split("/")[1].startswith("hybrid")])
    return matched + teachers


@lru_cache(maxsize=None)
def model(name):
    source, arm, budget, seed = name.split("/")
    if source == "horizon":
        return read(BASE, int(seed), arm)
    if source == "teacher":
        return p.read_model(ARCHIVE, int(seed), "gnn_il")
    return load(OUT, int(seed), arm, int(budget))


def is_hybrid(name):
    source, arm, *_ = name.split("/")
    return arm in OPTIONS if source == "horizon" else arm.startswith("hybrid")


@torch.inference_mode()
def play(engine, graph, starts, count, name):
    """Return steps, captured and the hybrid's first-move capture probability."""
    active = engine.reset(starts)
    ids = active[:, 0]
    if not np.array_equal(ids, np.arange(len(ids))) or len(ids) < count:
        raise ValueError("Expected consecutive start IDs")
    net = model(name)
    source, arm, *_ = name.split("/")
    clocked = source == "horizon" and arm in OPTIONS
    repeat = p.Controller(graph, net, p.PENALTY) if arm == "repeat" else None
    n = len(active)
    steps, won = np.zeros(n, np.uint8), np.zeros(n, bool)
    forecast = np.full(n, np.nan, np.float32)
    for t in range(100):
        if repeat is not None:
            moves = repeat.choose(active)[0]
        else:
            x, legal = graph.encode(active[:, 1:])
            x = torch.from_numpy(x)
            args = (x, torch.full((len(x),), 100-t)) if clocked else (x,)
            scores = net(*args).squeeze(-1).numpy().copy()
            scores[~legal] = -np.inf
            moves = scores.argmax(1).astype(np.int32)
            if t == 0 and is_hybrid(name):
                law = net.distribution(*args).numpy()[np.arange(n), moves]
                forecast[:] = law[:, 1:].sum(1)
        steps[active[:, 0]] += 1
        active, wins, _ = engine.step(moves)
        won[wins] = True
        if not len(active):
            return steps[:count], won[:count], forecast[:count]
    raise RuntimeError("Episodes did not end at the horizon")


def tasks(suite):
    """Every (suite, split, map, start file, count, evader) of a suite."""
    plan = {"published": [("horizon", e) for e in ("P5", *NOISY)],
            "controls": [("controls", "P5"), ("horizon", "P5"),
                         ("controls", "P5eta:0.1"), ("controls", "P3")],
            "validation": [("validation", "P5")]}[suite]
    if suite != "published" and not (OUT/"frozen.json").exists():
        raise SystemExit("Freeze the training run first.")
    out = []
    for name, evader in plan:
        maps, count = split(name)
        out += [(suite, name, m, s, count, evader) for m, s in maps]
    return out


def shard(suite, name, maze, starts, count, evader):
    return OUT/"eval"/f"{suite}-{maze.stem}-{evader.replace(':', '')}.npz"


def save(args, names, steps, won, forecast, g4):
    dest = shard(*args)
    _, name, maze, _, _, evader = args
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, models=np.array(names), steps=steps, captured=won, forecast=forecast, g4=g4,
                        meta=json.dumps(dict(map=maze.stem, split=name, evader=evader)))
    tmp.replace(dest)


def task(args):
    suite, name, maze, starts, count, evader = args
    dest = shard(*args)
    if dest.exists():
        return f"{dest.stem} cached"
    begin = monotonic()
    engine = _arena.Arena(maze, evader)
    graph = _encode.Encoder(p.Graph(*_engine.Layout(maze).graph()))
    names = roster(suite, evader)
    results = [play(engine, graph, starts, count, m) for m in names]
    steps, won, forecast = map(np.stack, zip(*results))
    rows = engine.reset(starts)
    g4 = np.zeros(len(rows), bool)
    while len(rows):
        rows, wins, _ = engine.step(None)
        g4[wins] = True
    save(args, names, steps, won, forecast, g4[:count])
    return f"{dest.stem} {won.mean():.1%} mean, G4 {g4[:count].mean():.1%}, {monotonic()-begin:.0f}s"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suite", choices=("published", "controls", "validation"), required=True)
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    p.init_worker()
    (OUT/"eval").mkdir(parents=True, exist_ok=True)
    p.parallel(task, tasks(args.suite), args.jobs)


if __name__ == "__main__":
    main()
