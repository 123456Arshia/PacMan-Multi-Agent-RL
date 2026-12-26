# Checks on the learning-system v1 proposal (2026-11-08)

Evidence behind `docs/DESIGN.md` sections 4-9. **These are exploratory prototypes, not the project's simulator or trainer.**
The Python simulations follow the rules written in the run (below), which are close to, but not identical to, the final
rules in DESIGN.md (for example, here ghosts start in the cage and may pass the gate).

## Files

| File | What it is |
|---|---|
| `bench_vdn_cnn.cpp` | LibTorch build of the proposed network (3 conv + FC 128 + dueling head) and one full shared-VDN Double-DQN update on random tensors (B=64 joint transitions x 4 ghosts) |
| `bench_log.txt` | Its output with 1, 2 and 4 threads |
| `pursuit_sim_a.py`, `results_a.json` | Scripted pursuit baselines on the vendored 20x29 maze, implementation A |
| `pursuit_sim_b.py`, `results_b.json` | The same spec, written **independently** (implementation B) to cross-check A |

## Reproduce

```bash
g++ -std=c++20 -O2 bench_vdn_cnn.cpp -I/opt/libtorch/include -I/opt/libtorch/include/torch/csrc/api/include -L/opt/libtorch/lib -Wl,-rpath,/opt/libtorch/lib -ltorch -ltorch_cpu -lc10 -o bench
```

```bash
python3 -I pursuit_sim_a.py ../../third_party/qt-pac-man/game_objects/map_objects/map.txt results_a.json
```

```bash
python3 -I pursuit_sim_b.py ../../third_party/qt-pac-man/game_objects/map_objects/map.txt results_b.json
```

Both simulations take about 3 seconds. Re-running them reproduces the stored JSON exactly (checked).

## Rules used by the simulations

20x29 grid; walls `1`; the gate `2` is passable for ghosts only; Pac-Man never enters the gate or the 10-cell cage.
Ghosts start on the four `g` cells (first k). Pac-Man starts on `p` ("fixed") or on a random free cell at ghost-graph
distance >= 8 from every ghost ("random"). All agents move simultaneously; ghosts take one of 4 legal moves, Pac-Man one of 4 legal
moves or STAY. Capture = same cell after the move, or a ghost and Pac-Man swapped cells. Deadline 500 steps. 200 episodes
(seeds 0-199) per configuration.

Policies (all scripted): Pac-Man *stationary*, *random* (uniform over legal moves and STAY), *flee* (pick the move or STAY that
maximises BFS distance to the nearest ghost's current cell). Ghosts *greedy* (step along a shortest path to Pac-Man's current cell)
or *random*.

## Results (A and B agree on every row)

Capture rate with Wilson 95% interval; median capture step among captures.

| Ghosts | Pac-Man | fixed start | random start |
|---|---|---|---|
| 1 greedy | stationary / random | 100%, median 26-27 | 100%, median 19 |
| 1 greedy | flee | **0%** [0, 2] | **0%** [0, 2] |
| 2 greedy | flee | 91% [86, 94], median 27 | 69% [62, 75], median 28 |
| 3 greedy | flee | 98% [95, 99] | 89% [84, 93] |
| 4 greedy | flee | 100% [98, 100] | 87.5% [82, 91] |
| 4 random | random | 65% [58, 71], median 291 | 75% [69, 80], median 214 |
| 4 random | flee | 0.5% [0, 3] | 0.5% [0, 3] |

Maze facts (both implementations): Pac-Man graph 286 cells, one component, cycle rank 31, no dead ends, diameter 43,
mean pairwise distance 17.3, no wrap-around tunnel. The maze graph is bipartite.

Benchmark (one process, measured): 85 ms per update with 1 thread, 57 ms with 2, 34 ms with 4; acting for 4 ghosts 0.32 ms.
Four 1-thread processes in parallel: about 95-106 ms per update each (39.8 updates/s in total).

## Findings that came from reviewers, not from these files

The verification run also had an RL review whose findings were each challenged by two sceptical reviewers. Two results quoted in
DESIGN.md came from scripts those reviewers wrote and ran, which are **not** stored here:

* an exact backward-induction analysis showing one ghost can never catch the *flee* script or an optimal evader (0 of 81,510 starts);
* a parity measurement: on this bipartite maze, if neither side can stay, one greedy ghost against flee captured 0/1000 at odd start parity and 517/1000 at even parity.

They should be re-derived by the C++ simulator's tests in Stage 2 before being relied on.
