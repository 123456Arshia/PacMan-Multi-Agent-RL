#!/usr/bin/env python3
"""Replay the two games in demo/pursuit.json with the frozen teacher and exact solver.

Needs the engine and pm_oracle (python/README.md) and the packages of python/build_arena.py.
From the code/ directory, with the folders of the compiled modules on the path, run
PYTHONPATH=build/python:build/gpu:python python3 scripts/pursuit_replay.py --check
Omit --check to save a fresh copy under build/demo/pursuit.json. Near ties
of the network's scores can vary across PyTorch builds.
"""
import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

import _encode
import _engine
import horizon_traces as traces
from flow_study.run import ARCHIVE
from pursuit import phase2 as p
from pursuit_figure import DATA, ROOT, archived

MAP, SEED = "controls_maze_b_s8201", 0
MAZE = ROOT/f"maps/controls/test/{MAP}.txt"
STARTS = ROOT/f"maps/controls/starts/{MAP}_test.txt"


def play(start, choose):
    """Play all starts of the map. Return the positions, moves and result of one of them."""
    engine = _engine.Layout(MAZE)
    active, states, moves = engine.reset(STARTS), [], []
    while len(active):
        chosen = choose(active[:, 1:])
        for i in np.flatnonzero(active[:, 0] == start):
            states.append(active[i, 1:].tolist())
            moves.append(int(chosen[i]))
        active, wins, losses = engine.step(chosen)
        if start in wins or start in losses:
            return states, moves, start in wins
    raise ValueError("Unfinished game")


def teacher():
    net = p.read_model(ARCHIVE, SEED, "gnn_il")
    graph = _encode.Encoder(p.Graph(*_engine.Layout(MAZE).graph()))

    @torch.inference_mode()
    def choose(states):
        x, legal = graph.encode(states)
        q = net(torch.from_numpy(x)).squeeze(-1).numpy().copy()
        q[~legal] = -np.inf
        return q.argmax(1).astype(np.int32)
    return choose


def solver(oracle, cache):
    subprocess.run([oracle, "--map", MAZE, "--golden-dir", ROOT/"configs", "--cache", cache,
                    "--stats-out", f"{cache}/stats.tsv"], check=True, stdout=subprocess.DEVNULL)
    judge = _engine.Layout(MAZE)
    active = judge.reset(STARTS)
    while len(active):  # the engine audits positions only after its own games are over
        active, _, _ = judge.step(None)

    def choose(states):
        best = judge.audit(str(cache), states)[:, 1]
        return np.array([(int(k) & -int(k)).bit_length()-1 for k in best], np.int32)
    return choose


def record(games):
    """Check both games in the C++ simulator and add their last positions."""
    traces.MAZE, traces.STARTS = MAZE, STARTS
    ends = traces.terminals([line for start, (states, moves, won) in games for line in
                             (f"{start} {len(moves)} {int(won)}",
                              *(" ".join(map(str, [*s, m])) for s, m in zip(states, moves)))])
    grid = MAZE.read_text().splitlines()[:20]
    cells = [[r, c] for r, row in enumerate(grid) for c, v in enumerate(row) if v != "1"]
    for (_, (states, moves, _)), (*last, kind) in zip(games, ends):
        yield dict(captured=bool(kind), moves=len(moves), capture_type=[None, "same_cell", "swap"][kind],
                   positions=[[cells[i] for i in s] for s in [*states, last]])


def replay(oracle):
    rows, _, _ = archived(dict(map=MAP, evader="P5", teacher_seed=SEED))
    start = [won for _, won in rows].index(0)
    with (ROOT/f"maps/controls/oracle/{MAP}.csv").open() as f:
        bound, = [int(r["T_start"]) for r in csv.DictReader(f) if r["start_id"] == str(start)]
    p.init_worker()
    with tempfile.TemporaryDirectory() as cache:
        games = [(start, play(start, choose)) for choose in (solver(oracle, cache), teacher())]
        best, learned = record(games)
    if (learned["moves"], learned["captured"]) != rows[start]:
        raise SystemExit("The replayed teacher differs from the archive")
    return start, dict(guaranteed_moves=bound, **best), learned


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--check", action="store_true", help="compare a fresh replay with the JSON")
    cli.add_argument("--oracle", default=ROOT/"build/imit/src/app/pm_oracle", help="the pm_oracle program")
    args = cli.parse_args()
    data = json.loads(DATA.read_text())
    found = dict(zip(("start_id", "solver", "teacher"), replay(args.oracle)))
    if args.check:
        if any(data[k] != v for k, v in found.items()):
            raise SystemExit(f"The replay differs from {DATA.relative_to(ROOT)}")
        print(f"Both replayed games equal {DATA.relative_to(ROOT)}")
    else:
        target = ROOT / "build/demo/pursuit.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({**data, **found}, separators=(",", ":"))+"\n")
        print("Wrote", target.relative_to(ROOT))
