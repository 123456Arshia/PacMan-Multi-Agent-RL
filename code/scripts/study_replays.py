"""Reconstruct one paired P5 example from each of the 36 test maps on CPU.

From code/ after building the Python engine, run
python3 scripts/study_replays.py --check
Omit --check to write demo/study_replays.json. The archive stores outcomes and
durations, so the paths are illustrative reconstructions. With model seed 0
fixed, take the lowest start ID on each map where both policies reproduce
their archived capture flags and step counts, regardless of which wins.
Near ties in network scores can lead to different paths on other hardware.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("build/python", "python")]
import _engine
import controls_report as report
from controls_study.learner import network
from horizon_traces import REPLAY
from pursuit import phase2

DEST = ROOT / "demo/study_replays.json"
SPLIT = ("controls", "controls", "P5")
SEED = 0
POLICIES = {"teacher": "teacher/greedy/0", "hybrid_n5": "controls/hybrid_n5/192"}


def models():
    teacher = phase2.read_model(ROOT / "results/phase2", SEED, "gnn_il")
    hybrid = network("hybrid_n5")
    weights = torch.load(report.DATA / f"models/seed{SEED}.pt", weights_only=True, map_location="cpu")
    hybrid.load_state_dict(weights["states"]["hybrid_n5"][192])
    return {"teacher": teacher.eval(), "hybrid_n5": hybrid.eval()}


def build_replay(scratch):
    """Compile the benchmark's terminal-state checker once for all 36 layouts."""
    build = ROOT / "build/imit"
    cache = dict(line.split("=", 1) for line in (build / "CMakeCache.txt").read_text().splitlines()
                 if "=" in line and not line.startswith(("#", "//")))
    flags = cache.get("OpenMP_CXX_FLAGS:STRING", "")
    source = Path(scratch) / "replay.cpp"
    exe = source.with_suffix("")
    source.write_text(REPLAY)
    subprocess.run([cache.get("CMAKE_CXX_COMPILER:FILEPATH", "c++"), "-std=c++20", "-Isrc", source,
                    build / "src/exact/libpm_exact.a", build / "src/sim/libpm_sim.a",
                    *([] if flags.endswith("NOTFOUND") else flags.split()), "-o", exe],
                   cwd=ROOT, check=True)
    return exe


@torch.inference_mode()
def play(engine, graph, starts, model, start):
    """Retain a prefix through the selected start, which has its own RNG stream."""
    active = engine.reset(starts)[:start+1]
    engine.restrict_batch(start+1)
    if active[-1, 0] != start:
        raise ValueError(f"Missing start {start} in {starts}")
    states, moves = [], []
    for _ in range(100):
        states.append(active[-1, 1:].tolist())
        x, legal = graph.encode(active[:, 1:])
        # Only the last row is the selected start. Earlier IDs play their
        # first legal pair, which cannot affect this episode or its RNG.
        actions = legal.argmax(1).astype(np.int32)
        scores = model(torch.from_numpy(x[-1:])).squeeze().numpy()
        actions[-1] = np.where(legal[-1], scores, -np.inf).argmax()
        moves.append(int(actions[-1]))
        active, wins, losses = engine.step(actions)
        if start in wins or start in losses:
            return states, moves, start in wins
    raise ValueError(f"Unfinished game on {starts}, start {start}")


def example(maze, expected, nets, exe):
    layout = ROOT / f"maps/controls/test/{maze}.txt"
    starts = ROOT / f"maps/controls/starts/{maze}_test.txt"
    engine = _engine.Layout(layout)
    graph = phase2.CachedGraph(phase2.Graph(*engine.graph()))
    grid = ["".join("#" if c == "1" else "." for c in row)
            for row in layout.read_text().splitlines()[:20]]
    cells = [[x, y] for y, row in enumerate(grid) for x, c in enumerate(row) if c == "."]
    if len(cells) != len(engine.graph()[0]):
        raise ValueError(f"Disconnected grid on {maze}")

    for start in range(100):
        games = {name: play(engine, graph, starts, model, start) for name, model in nets.items()}
        observed = {name: (won, len(moves)) for name, (_, moves, won) in games.items()}
        archived = {name: (bool(wins[start]), int(steps[start]))
                    for name, (wins, steps) in expected.items()}
        if observed == archived:
            break
        print(f"Skipping {maze} start {start}, CPU {observed}, archive {archived}", flush=True)
    else:
        raise ValueError(f"No paired match for {maze}")

    paths, records = {}, []
    for name, (states, moves, won) in games.items():
        paths[name] = states
        records.append(f"{start} {len(moves)} {int(won)}")
        records.extend(" ".join(map(str, [*s, m])) for s, m in zip(states, moves))

    # The engine drops finished rows. Check the whole path in C++ and recover
    # the final positions, including the last step of a timeout or edge swap.
    ends = subprocess.check_output([exe, layout, starts], cwd=ROOT, text=True,
                                   input="\n".join(records)).splitlines()
    policies = {}
    for (name, states), line in zip(paths.items(), ends, strict=True):
        *last, kind = map(int, line.split())
        frames = [[cells[i] for i in s] for s in [*states, last]]
        policies[name] = dict(captured=bool(kind), steps=len(states),
                              capture_type=[None, "same_cell", "swap"][kind], frames=frames)
    initial = policies["teacher"]["frames"][0]
    if initial != policies["hybrid_n5"]["frames"][0]:
        raise ValueError(f"Different openings on {maze}")
    return dict(map=maze, seed=SEED, start_id=start, grid=grid, initial=initial, policies=policies)


def generate():
    torch.set_num_threads(1)
    report.verify()
    study, nets = report.Study(), models()
    examples = {}
    with tempfile.TemporaryDirectory() as scratch:
        exe = build_replay(scratch)
        for i, maze in enumerate(study.maps[SPLIT]):
            expected = {name: study.steps[SPLIT + (key,)][i][SEED][:2]
                        for name, key in POLICIES.items()}
            examples[maze] = example(maze, expected, nets, exe)
            print(f"{maze} start {examples[maze]['start_id']}", flush=True)
    return examples


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify the stored examples without writing")
    args = cli.parse_args()
    result = generate()
    if args.check:
        if result != json.loads(DEST.read_text()):
            raise SystemExit(f"Reconstruction differs from {DEST}")
    else:
        DEST.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(f"Verified both outcomes and durations on {len(result)} maps")
