"""Rebuild the static example using the frozen models and compiled CPU simulator.

From the project root after building the Python engine, run
PYTHONPATH=build/python:python python3 scripts/horizon_traces.py --check
Omit --check to write demo/traces.json. Near ties can vary across PyTorch builds.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from horizon_study.run import BASE, SPLIT, Play, p, read

MAP = "horizon_maze_b_s6004"
SEED = 0
POLICIES = ("horizon_il", "base", "qr", "flow")
MAZE = SPLIT / "test" / f"{MAP}.txt"
STARTS = SPLIT / "starts" / f"{MAP}_test.txt"
DEST = p.ROOT / "demo/traces.json"


def select_example():
    """Pick an illustrative case deterministically from the archived outcomes."""
    cases = {}
    with (BASE / "test_episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if r["map"] == MAP and int(r["seed"]) == SEED and r["policy"] in POLICIES:
                cases.setdefault(int(r["start_id"]), {})[r["policy"]] = r
    if len(cases) != 200 or any(len(rows) != len(POLICIES) for rows in cases.values()):
        raise ValueError("Incomplete test records")
    for i, rows in sorted(cases.items()):
        if rows["horizon_il"]["captured"] == "1" and rows["base"]["captured"] == "0":
            return i, rows
    raise ValueError("No illustrative case")


def collect(engine, graph, start, name, record):
    """Run the original 200-start batches, retaining one path and its joint moves."""
    player = Play(graph, read(BASE, SEED, name), "cpu", name)
    active = engine.reset(STARTS)
    states, actions, visits = [], [], 0
    for _ in range(100):
        j = int(active[:, 0].searchsorted(start))
        if j >= len(active) or active[j, 0] != start:
            raise ValueError("Missing active start")
        moves, repeated, _ = player.choose(active)
        states.append(active[j, 1:].tolist())
        actions.append(int(moves[j]))
        visits += int(repeated[j])
        active, wins, losses = engine.step(moves)
        if start in wins or start in losses:
            break
    else:
        raise ValueError("Unfinished episode")
    observed = (int(start in wins), len(actions), visits)
    if observed != tuple(int(record[k]) for k in ("captured", "steps", "revisits")):
        raise ValueError(f"CPU replay differs from archived GPU row for {name}")
    return states, actions


# The batched Python API drops finished rows. Replay the joint moves in the
# simulator to recover terminal positions and verify every intermediate state.
REPLAY = r"""
#include "exact/p5.hpp"
#include "sim/startset.hpp"
#include <iostream>
int main(int argc, char** argv) {
    using namespace pm;
    auto m = Maze::load(argv[1]);
    auto batch = StartSet::load(argv[2], m);
    P5Policy evader(load_or_build_forced_table(m, forced_table_golden_path("configs", m), false, 1));
    int id, n, captured;
    while (std::cin >> id >> n >> captured) {
        auto s = batch.starts.at(id);
        if (batch.ids.at(id) != id) return 1;
        Stream rng(stream_key("eval-ties", 0, id));
        for (int i = 0; i < n; i++) {
            int p, a, b, action;
            if (!(std::cin >> p >> a >> b >> action)) return 2;
            if (s.pac != p || s.ghost[0] != a || s.ghost[1] != b) return 3;
            const int pair[] = {action & 3, action >> 2};
            const int move = evader.act(m, s, rng);
            rng.uniform01();
            rng.uniform01();
            auto result = step(m, s, move, pair, 100);
            if (result.done != (i + 1 == n)) return 4;
            s = result.next;
            if (result.done) {
                if (result.captured != captured) return 5;
                std::cout << s.pac << ' ' << s.ghost[0] << ' ' << s.ghost[1] << ' '
                          << int(result.type) << '\n';
            }
        }
    }
}
"""


def terminals(records):
    build = p.ROOT / "build/imit"
    cache = dict(line.split("=", 1) for line in (build / "CMakeCache.txt").read_text().splitlines()
                 if "=" in line and not line.startswith(("#", "//")))
    flags = cache.get("OpenMP_CXX_FLAGS:STRING", "")
    with tempfile.TemporaryDirectory() as scratch:
        src = Path(scratch) / "replay.cpp"
        exe = src.with_suffix("")
        src.write_text(REPLAY)
        subprocess.run([cache.get("CMAKE_CXX_COMPILER:FILEPATH", "c++"), "-std=c++20", "-Isrc", src,
                        build / "src/exact/libpm_exact.a", build / "src/sim/libpm_sim.a",
                        *([] if flags.endswith("NOTFOUND") else flags.split()), "-o", exe],
                       cwd=p.ROOT, check=True)
        lines = subprocess.check_output([exe, MAZE, STARTS], cwd=p.ROOT, text=True,
                                        input="\n".join(records)).splitlines()
    return [list(map(int, line.split())) for line in lines]


def fixture():
    p.init_worker()
    start, rows = select_example()
    engine = p._engine.Layout(MAZE)
    graph = p.CachedGraph(p.Graph(*engine.graph()))
    grid = ["".join("#" if c == "1" else "." for c in row)
            for row in MAZE.read_text().splitlines()[:20]]
    cells = [[x, y] for y, row in enumerate(grid) for x, c in enumerate(row) if c == "."]
    if len(cells) != len(engine.graph()[0]):
        raise ValueError("Expected a connected grid")
    paths, records = {}, []
    for name in POLICIES:
        states, moves = collect(engine, graph, start, name, rows[name])
        paths[name] = states
        records.append(f"{start} {len(moves)} {rows[name]['captured']}")
        records.extend(" ".join(map(str, [*s, m])) for s, m in zip(states, moves))
    policies = {}
    for name, final in zip(POLICIES, terminals(records), strict=True):
        frames = [[cells[idx] for idx in state] for state in [*paths[name], final[:3]]]
        policies[name] = dict(captured=bool(final[3]), steps=len(frames)-1,
                              capture_type=[None, "same_cell", "swap"][final[3]], frames=frames)
    initial = policies["base"]["frames"][0]
    if any(path["frames"][0] != initial for path in policies.values()):
        raise ValueError("Initial positions differ")
    return dict(map=MAP, seed=SEED, start_id=start,
                selection="First start ID on this map and seed where horizon_il captures and base times out. Illustrative only.",
                coordinates="Zero-based [x,y] from top left. Each frame lists evader, pursuer A and pursuer B.",
                grid=grid, initial=initial, policies=policies)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = fixture()
    if args.check:
        if result != json.loads(DEST.read_text()):
            raise ValueError("Replay differs from the stored example")
    else:
        DEST.parent.mkdir(exist_ok=True)
        DEST.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(MAP, SEED, result["start_id"], result["initial"])
    for key, row in result["policies"].items():
        print(key, row["steps"], row["capture_type"], row["frames"][-1])
