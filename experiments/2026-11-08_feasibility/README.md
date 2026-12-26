# Feasibility study for the ghost-learning experiments (2026-11-08)

Read-only design calculations. **No learning was run.** Everything here is scratch research code written to answer
"is the task hard enough, and where can learning add something over credible heuristics?". It is not the project's
simulator. The plan built on these results is `docs/EXPERIMENT_PLAN.md`.

| Folder | Contents |
|---|---|
| `maps/` | Six 20x29 candidate maps: `arena_pillars` (debug), `vendored` (upstream maze), `branch_a` (dead ends), `loops_a`, `loops_b` (pincer), `choke_rooms` (held-out family) |
| `maps_tools/` | Map generator, graph statistics (`stats.json`, `tables.md`), a first exact solver plus baselines (`analyze.cpp`) |
| `solver/` | Exact solver (`solver.cpp`): worst-case forced capture (R-game, both information orders) and optimal team against a known scripted Pac-Man (R-opt), validated against a Python brute force (`brute.py`, `val/`) |
| `heuristics/` | Contract simulator with Pac-Man policies P0-P4 and ghost heuristics G0-G4 (`sim.cpp`); 1200 configurations x 500 episodes (`results.csv`, `tables_summary.md`, `tables_full.md`) |
| `calc/` | Return calculations for reward/discount/horizon variants (`returns.py`, `task1_tables.md`) and LibTorch update/acting benchmarks for three networks (`bench.cpp`, `task2_tables.md`) |
| `solver_check/` | Independent re-implementation on the vendored map (forced capture, R-opt, G2/G3 exact evaluation) |
| `stage0/` | Short horizons (H = 50/100/150), minimax evader P5, coordinated heuristic G5, exact policy evaluation of G2/G5 (`tables.md`, `*.csv`, `stage0.cpp`) |
| `stage0_check/` | Independent re-implementation of P5 and of the decisive vendored numbers (`p5.cpp`, logs) |

Some scripts contain absolute scratch paths from the session that produced them; adjust paths before re-running.
Rules used everywhere: simultaneous joint steps; ghosts take one of 4 legal moves and always move; Pac-Man takes 4 legal moves
or STAY; capture = same cell or swapped cells; gate and cage of the vendored maze are walls; random starts put every ghost
at BFS distance >= 8 from Pac-Man.
