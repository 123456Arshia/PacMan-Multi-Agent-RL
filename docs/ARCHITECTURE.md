# Implementation architecture (C++20)

> These are the detailed interface notes the code was built against. For a short introduction, start with the [tour of the C++ code](CPP.md).

This is the contract the code is built against. It implements `docs/EXPERIMENT_PLAN.md`; where the two differ,
the plan's rules win and this file must be corrected. Research code in `experiments/2026-11-08_feasibility/`
(`heuristics/sim.cpp`, `stage0/stage0.cpp`, `solver/solver.cpp`) defines the reference behaviour of the scripted
policies and the exact solver. It may be ported, but the production code lives under `src/`.

## Layout

```
CMakeLists.txt            root project "pacman_rl": C++20, Release by default, enable_testing()
maps/                     the six 20x29 maps (copied from experiments/2026-11-08_feasibility/maps/)
maps/starts/              frozen start-set files (section "Start sets")
configs/                  run configurations (key=value)
src/sim/      -> pm_sim     maze, state, rules, RNG streams, start sets, Pac-Man P1-P3, ghost heuristics G0-G5, traces, sha256. No LibTorch.
src/exact/    -> pm_exact   order-(b) forced-time table and P5, exact policy evaluation, R-opt, discounted optimum. OpenMP. No LibTorch.
src/rl/       -> pm_rl      observation encoder, network, replay, the three learners, trainer, evaluator. Links LibTorch.
src/app/      -> executables (pm_starts, pm_ptable, pm_baselines, pm_exact, pm_train, pm_eval, pm_imitate)
tests/        -> pm_tests   one test executable per module, registered with CTest; plain C++ (no external test framework)
```

`env_check/` and `ui/` were separate CMake projects in the development repository and are not included here. LibTorch is found through `CMAKE_PREFIX_PATH` (set to
`/opt/libtorch` in the cloud environment). Targets that need LibTorch are skipped with a message if it is missing.

## Conventions

* Namespace `pm`. Headers `*.hpp`, sources `*.cpp`, formatted with the repository `.clang-format`.
* No global mutable state. No `std::rand`, `std::random_device` or `std::uniform_*_distribution` anywhere.
* Every function that draws random numbers takes a `pm::Stream&`.
* Cell ids are indices into the maze's free component (0..n-1, row-major order of (row, col)).

## RNG (`src/sim/rng.hpp`)

* `uint64_t splitmix64(uint64_t& x)` (the standard constants).
* `uint64_t stream_key(std::string_view purpose, uint64_t seed, uint64_t index)` combines FNV-1a of `purpose` with
  `seed` and `index` through splitmix64.
* `class Stream`
  * constructed from a key;
  * `next_u64()` is splitmix64 on internal state;
  * `uniform(n)` uses Lemire multiply-shift with rejection, returning 0..n-1;
  * `uniform01()` uses the top 53 bits.
* **Purposes:**

| Purpose | Index | Used for |
|---|---|---|
| `train-starts` | episode | training start states |
| `train-env` | episode | Pac-Man tie-breaks during training |
| `explore` | episode | epsilon draws and random actions |
| `eval-ties` | start id | P5/P3 ties **and** evaluation epsilon during evaluation, drawn in step order |
| `replay-sample` | update index | replay sampling |
| `net-init` | network index | network initialisation (seed LibTorch from this) |
| `startset-<name>` | draw | generating start-set files |

## Maze (`src/sim/maze.hpp`)

* `Maze::load(path)` reads the first 20 lines, which must be exactly 29 characters each.
  * '1' is a wall. For a file that contains the characters '2', '3' and 'g' (the vendored map), those are walls too.
  * Every other character is free. 'p' marks the Pac-Man default start; 'G' marks the ghost default starts (up to 4, in reading order).
  * The vendored map's default ghosts are (7,12), (7,13), (7,15), (7,16).
* Exposes:
  * `rows()=20`, `cols()=29`, `n()` = cells in the component containing 'p' (else the largest component);
  * `cell_of(r,c)` (-1 if not in the component), `rc_of(cell)`;
  * `neighbor(cell, dir)` with dir 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT (-1 if blocked). **Wrap-around:** a move off
    an edge re-enters on the opposite edge when both edge cells are free (horizontal wrap edge (r,0)-(r,28),
    vertical wrap edge (0,c)-(19,c)). Wrap edges are ordinary graph edges (components, degree, dist, legal masks,
    capture, the exact solvers, P5, heuristics); a map with a solid outer wall has none;
  * `dist(a,b)` all-pairs BFS (uint16), `diameter()` (largest `dist`, computed once at load), `wall(r,c)`;
  * `manhattan(a,b)`: per axis the shorter of the direct and the wrapped offset (rows 20-|dr|, columns 29-|dc|),
    the wrapped offset only on an axis with at least one wrap edge; plain |dr|+|dc| on bordered maps;
  * `wraps()`, `wraps_horizontal()`, `wraps_vertical()`, `num_wrap_edges()`;
  * `bipartite()`: two-colourable. True for every bordered map; false when a cycle winds an odd number of
    times through horizontal wrap edges (29 columns are odd);
  * `file_sha256()`, `name()`.
* `Dir` enum: `UP=0, DOWN=1, LEFT=2, RIGHT=3, STAY=4`.

## State and rules (`src/sim/game.hpp`)

* `struct State { int pac; std::array<int,4> ghost; int k; int t; }`. Ghost slots 0..k-1 are active.
* `uint8_t ghost_legal(cell)` is a 4-bit mask, never 0. `uint8_t pac_legal(cell)` is a 5-bit mask with STAY always legal.
* `StepResult step(const Maze&, const State&, int pac_action, const int* ghost_actions, int H)`
  * Asserts legality. Applies all moves at once.
  * `captured`: some ghost on Pac-Man's new cell (`CaptureType::SameCell`), or some ghost and Pac-Man swapped cells (`CaptureType::Swap`).
  * `t+1`. `timeout = !captured && t+1 >= H`. `done = captured || timeout`. `reward = captured ? 1 : 0`.
* Protocol R: `State sample_start(const Maze&, int k, Stream&)`.
  * Draw Pac-Man, then ghosts 0..k-1, each uniform over `n` cells.
  * Redraw the **whole** tuple until every ghost has `dist >= 8` from Pac-Man.
  * Ghosts may coincide. `t = 0`.

## Start sets (`src/sim/startset.hpp`)

Text file:
* Comment lines start with '#': `# map <name> sha256 <hex>`, `# k <k>`, `# purpose <...>`.
* Then one line per start: `id pr pc g0r g0c g1r g1c ...` in (row, col) coordinates.

`load`/`save`, plus `sha256` of the file contents. Planned files, generated by `pm_starts`:

| File | Contents |
|---|---|
| `maps/starts/loops_a_val.txt` | the 500 `stage0` starts: research `sample_start`, mt19937_64 seeded with i = 0..499, k=2. Generated once by a small exporter that reuses the research code verbatim, then frozen. |
| `maps/starts/<map>_test.txt` | for `loops_a`, `loops_b`, `vendored`, `branch_a`: 500 starts each from stream `startset-<map>-test`, k=2, protocol R. For `loops_a`, reject tuples (and their slot-swapped twins) that are in the validation file. |
| `maps/starts/loops_a_k1_val.txt`, `maps/starts/loops_a_k1_test.txt` | k=1 sets for the sanity gate |

## Scripted Pac-Man (`src/sim/pacman.hpp`, `src/exact/p5.hpp`)

Interface: `struct PacmanPolicy { virtual int act(const Maze&, const State&, Stream&) = 0; virtual std::string name() const = 0; }`.

| Policy | Rule |
|---|---|
| P1 random | uniform over legal options (STAY included) |
| P2 flee-geo | over legal options, maximise the minimum Manhattan distance (`Maze::manhattan`, wrap-aware on borderless maps) from the option cell to the ghosts' **current** cells; uniform among ties |
| P3 flee-bfs | as P2 with `dist` |
| P5 minimax evader (k=2 only) | uses the order-(b) forced-time table W(p, a, b): the number of steps to forced capture when Pac-Man commits first; 0 = terminal, `UINT16_MAX` = not forced. Option value `T(o) = min over the joint ghost replies (a', b')` of: 1 if that reply captures (same cell or swap with Pac-Man's move to o), else 1 + W(o, a', b'). Choose the option with the largest T. Only when T is infinite (not forced) are ties broken by the larger min-dist from o to the current ghosts; all other ties are broken uniformly. Must equal `stage0/stage0.cpp` `p5_act` on every state (test). |
| P5-eta | with probability eta, uniform over legal options; else P5 |

## Ghost heuristics (`src/sim/heuristics.hpp`)

* `struct GhostTeamPolicy { virtual void act(const Maze&, const State&, Stream&, int* out) = 0; name(); }`.
* G0-G5 are defined exactly as in `experiments/2026-11-08_feasibility/heuristics/sim.cpp` (G0-G4) and `stage0/stage0.cpp` (G5). Port them; only the RNG calls change.
* Wrapper `EpsilonTeam(base, eps)`: each ghost independently, with probability eps, takes a uniform legal move instead of the base move. The epsilon draw and uniform move use the same stream.

## Traces (`src/sim/trace.hpp`)

A text file:
* header lines `# key value` (format 1, run id, policy, checkpoint, map, map sha256, P5 table hash, k, H, start id, start tuple, eval eps, rng key);
* then one line per step: `t pac g0 g1 ... | a_pac a_g0 a_g1 ... | mask_g0 mask_g1 ... | q... | r shaping`;
* then a footer `# end reason captured|timeout step T type same|swap|none`.

`replay_trace()` feeds the stored actions into `step()` and checks every position, reward and the end reason.

## Exact module (`src/exact/`)

All functions are k=2 only, port `solver/solver.cpp` and `stage0/stage0.cpp`, and are OpenMP-parallel and deterministic.

* **Forced-time table** (order b). Synchronous Jacobi sweeps: sweep t uses only entries set in earlier sweeps.
  * Stored as a full `n^3` uint16 array with index `(p*n + a)*n + b`, filled for all a, b (symmetric).
  * Canonical hash: SHA-256 over the header (`map sha256 | n | "orderb-v1"`) then `W(p,a,b)` little-endian for p, a in 0..n-1, b in a..n-1.
  * Golden values are written to `configs/p5_<map>.txt` (sweeps, the protocol-R mean, median and max T, the hash) and checked at every load.
* **Exact policy evaluation.**
  * Given a memoryless stochastic ghost-team policy (a function returning the joint-action distribution over the 16 joint moves for a state) and a Pac-Man policy distribution, compute `V_h(s)` = P(capture within h) for h = 1..H.
  * Report the protocol-R mean (uniform over valid ordered tuples), the mean over a start-set file, and per-start values.
  * Must reproduce `stage0/eval_k2.csv` to 1e-9 for G2 and G5 vs P3 and P5.
* **R-opt(P)**: maximise P(capture within H) against a known Pac-Man distribution (reproduce `stage0/ropt_k2.csv`).
* **Discounted optimum** against a Pac-Man distribution: maximise `E[gamma^(T-1) 1{T<=H}]` by backward induction over (p, g0, g1, h) with ordered ghost slots.
  * Output per (state, h): the value and the **set** of optimal joint actions as a 16-bit mask (tolerance 1e-9).
  * Saved as a binary file (not committed) with a header and hash.
  * Also report the discounted optimum's own capture rate and RMST from the validation starts.

## RL module (`src/rl/`)

* **Observation** (`obs.hpp`): `encode(const Maze&, const State&, int slot, int H, float* planes /*6 or 7 *20*29*/, float* ctx /*6*/, bool dist_plane = false, bool egocentric = false)`; the batch encoders take the same trailing `dist_plane` and `egocentric` flags.

| Part | Content |
|---|---|
| Planes 0-2 | walls, Pac-Man, own ghost |
| Planes 3-5 | other slots in increasing slot order, skipping self; zero if inactive |
| Plane 6 (only with `obs_dist_plane=1`) | BFS distance to Pac-Man / max(1, map diameter) on free cells (wrap-aware, `Maze::dist`), 1.0 on walls; a deterministic function of planes 0-1, so no hidden information (ALGORITHMS.md section 4) |
| ctx | slot one-hot (4), k/4, (H-t)/H |
| Egocentric roll (only with `obs_egocentric=1`) | every plane above (0-5, and 6 if present) rolled over the 20x29 torus so the ghost's own cell is at (10, 14): `out[(r + 10 - r_i) mod 20][(c + 14 - c_i) mod 29] = in[r][c]`; ctx and legal mask unchanged; plane 2 is then always the 1 at (10, 14) (kept). A bijection; on wrap maps exactly the topology; (10, 14) is the centre of conv1's output cell (5, 7) (ALGORITHMS.md section 4) |

* **Network** (`net.hpp`): CNN-lite with a dueling head (plan section 3.4), 88,213 parameters for 6 planes and 6 context values; 88,357 with the distance plane (7 input planes: the first convolution has 7*9*16 + 16 = 1,024 parameters instead of 880). Both counts are asserted in tests. `DuelingNet(in_planes)` with `in_planes` 6 (default) or 7.
  * `forward(planes [B,6|7,20,29], ctx [B,6], legal_mask [B,4] bool) -> Q [B,4]`, with `Q = V + A - mean over legal of A`.
  * Illegal entries are **not** set to -inf in the output; masking is applied at selection.
* **Replay** (`replay.hpp`): ring buffer of compact joint transitions.
  * Each entry holds s (pac, ghosts, t), the actions [k], the reward, s' (pac, ghosts, t), `done`, and the capture type.
  * `sample(B, Stream&)` returns indices; batch tensors are built by re-encoding observations and legal masks.
* **Learners** (`learner.hpp`): `enum class Arm { Independent, Shared, VDN }`. One class handles all three:
  * Independent holds k networks (online and target each); Shared and VDN hold one.
  * `act(state, eps, Stream&) -> actions[k]`: greedy over legal actions; with probability eps per ghost (independent draws) a uniform legal action.
  * `update(batch indices)` computes Double-DQN targets with legal masks and `torch::where` for terminal entries, the per-arm loss of plan section 6.1, Adam, and gradient-norm clip 10. It returns the loss and the fitted-value statistics: per-ghost Q for Independent and Shared, Q_tot for VDN.
  * `sync_target()`, `save_snapshot(path, meta)`, `load_snapshot(path)` (checks the observation spec and network shape).
  * `LearnerConfig::obs_dist_plane` selects the observation; the snapshot's `obs_spec` / `net_shape` record it (`kObsSpecVersion` / `kNetShape` for 6 planes, the strings of every older snapshot, unchanged; `kObsSpecVersionDist` / `kNetShapeDist` for 7). `snapshot_obs_dist_plane(meta)` reads it back, so a loader builds the matching learner first; a learner refuses a snapshot or a batch of the other setting.
  * `LearnerConfig::obs_egocentric` selects the egocentric roll; `obs_spec` records it (`kObsSpecVersionEgo` = `obs-v1+ego ...`, `kObsSpecVersionDistEgo` = `obs-v1+dist+ego ...`; `net_shape` is the plane count's, the network being unchanged). `snapshot_obs_egocentric(meta)` reads it back; a learner refuses a snapshot of the other setting, and a batch whose `JointBatch::egocentric` differs.
  * **k=1 equivalence:** with the same seeds the three arms must produce bit-identical Q-values, targets, loss, gradients and parameters for 10 updates (test).
* **Trainer** (`trainer.hpp`). The config (key=value) holds: map, opponent (`P1|P3|P5|P5eta:<eta>`), k, H (100), gamma (0.99), arm, seed, lr, steps, batch (64), replay (100000), warmup (5000), update_every (4), target_every (100 updates), nstep (3), div_lo/div_hi (-1/2), eps_start (1.0), eps_end (0.05), eps_steps (100000, counted after warm-up), val_every (25000), val_file, out_dir, threads (1), shaping_coef (0 = off), shaping_potential (`bfs`), sight_coef (0 = off; sight potential, policy-preserving), sight_bonus (0 = off; per-step sight bonus, not policy-preserving), obs_dist_plane (0 = off; 1 = the 7th observation plane), obs_egocentric (0 = off; 1 = every plane rolled to the ghost's own cell). Multi-map keys (full syntax in `trainer.hpp`): maps_file, opponent_mix, opponent_schedule (empty = off), val_set, table_threads.
  * **Opponent curriculum** (`opponent_schedule`, ALGORITHMS.md section 6): `;`-separated segments `<start_joint_step>=<mix>`, each `<mix>` in the `opponent_mix` syntax (comma-separated `spec:weight`, the weight being the last `:` field) and validated the same way; the first segment starts at 0 and starts strictly increase (`parse_opponent_schedule`). An episode draws its opponent with the `opponent_mix` draw (`draw_train_opponent`, stream `train-opp`) on the mix of the segment in force at the joint step at which it begins (`schedule_segment`), so `0=<mix>` is bit-identical to `opponent_mix=<mix>`. Setting both `opponent_schedule` and `opponent_mix` is an error. Pac-Man objects (and the per-map P5 tables: golden files checked at start, tables built on first use) exist for the distinct specs of all segments. `run.txt` records `opponent_schedule=`, one `train_opponent` line per distinct spec (segments it appears in, episodes), and per segment a `schedule_segment` line (start, end, mix with whitespace removed, episodes, captures) and `schedule_opponent` lines (weight, probability, episodes, captures per mix entry); `train_log.csv` keeps its columns; the snapshot `extra` records `opponent=schedule:<text>`. Empty (default) is bit-identical to the trainer before the key existed.
  * **Distance plane** (`obs_dist_plane=1`, ALGORITHMS.md section 4): the networks take 7 input planes (88,357 parameters per network). The plane is computed whenever an observation is encoded (acting, validation, and `build_batch` for s and s' of each row with the row's own map, `mazes[e.map]`); the replay is unchanged. `run.txt` records the key in the config dump plus `observation=` / `network=` lines and `parameters_per_network`; snapshots record it in `obs_spec` / `net_shape` and as `obs_dist_plane=1` in `extra`. 0 (default) draws nothing extra, keeps the parameter creation order and count, and is bit-identical to the trainer before the key existed (`train_log.csv`, `val.csv`). The plane costs 580 table lookups per encoded state (`Maze::dist` is a precomputed all-pairs table). `pm_imitate` accepts the same key.
  * **Egocentric observation** (`obs_egocentric=1`, ALGORITHMS.md section 4): for ghost i every plane (walls, Pac-Man, self, teammates, and the distance plane if on) is rolled over the 20x29 torus so that ghost i's cell lands at (10, 14); ctx, legal mask and network are unchanged. Applied whenever an observation is encoded (acting, validation, `pm_eval`, `pm_imitate`, and `build_batch`: s and s' of each row rolled by that row's own ghost position at that state, on the row's own map); the replay is unchanged. Snapshots record it in `obs_spec` (`obs-v1+ego`, `obs-v1+dist+ego`) and as `obs_egocentric=1` in `extra`; `run.txt` has the key in the config dump (only when on) and the `observation=` line. 0 (default) leaves the canonical config text, every encoding and every output bit-identical to the trainer before the key existed. The roll is index arithmetic while the planes are written. `pm_imitate` accepts the same key.
  * **Sight reward** (`src/rl/shaping.hpp`, ALGORITHMS.md section 6, "Multi-component reward"): `line_of_sight(maze, g, p)` (same row or column, only free cells between, wrap edges by `Maze::neighbor`; same cell counts) and `sight(s)` = (ghosts with line of sight to Pac-Man) / k, a team quantity. `sight_coef` = c_s > 0 (variant A) adds `c_s * sight(s)` to the potential of the shaping path below (`Phi(terminal) = 0`, same telescoping, optimal policy unchanged). `sight_bonus` = b > 0 (variant B) adds the per-step team reward `b * sight(s_{t+1})` for a non-terminal `s_{t+1}`, summed with `gamma^j` over the n-step window (`JointBatch::bonus`); it is not potential-based and can change the optimal policy. Both are computed in `build_batch` from the stored positions on the entry's own map; the replay stores the true reward, and captures, `train_log.csv` and validation use it. Both 0 (default) is bit-identical to the trainer before the keys existed; the keys are written to `run.txt` (config dump, a formula line, `reward_divergence_bounds=`) and the snapshot's `extra` only when on. `Learner::update` refuses a batch built with other sight settings.
  * **Shaping** (`src/rl/shaping.hpp`, ALGORITHMS.md section 6): with shaping_coef = c > 0, `build_batch` adds the potential-based term `gamma^m (1 - d) Phi(s_{t+m}) - Phi(s_t)` to the n-step team return at sample time, with `Phi(s) = -c * sum_i dist(g_i, pac) / (k * diameter(map))` on the entry's own map and `Phi(terminal) = 0` (CAPTURE and TIMEOUT). The replay stores the true reward; captures, `train_log.csv` and validation use it. c = 0 is bit-identical to the unshaped trainer. `run.txt` records both keys, the per-map diameters and the divergence bounds in force.
  * Writes `train_log.csv` (joint step, episodes, captures in the last 1,000 episodes, epsilon, loss, fitted-value min/max/mean, replay captures).
  * Writes `val.csv` (joint step, validation capture rate, RMST at eval eps 0) and a snapshot per validation.
  * Writes `run.txt` with all of: config, git commit (`git rev-parse HEAD` at start, or "unknown"), hashes, start time, wall time.
  * Divergence: if the fitted value leaves [div_lo, div_hi], the trainer writes `FAILED_divergence` and stops. With shaping the upper bounds (div_hi and the hard bound div_hard) are raised by shaping_coef, because shaped values are `Q - Phi(s)` with `-Phi(s)` in [0, shaping_coef]. The sight potential is in [0, sight_coef], so it lowers the lower bounds (div_lo and -div_hard) by sight_coef; the sight bonus raises the upper bounds by `sight_bonus * sum_{j<H} gamma^j` (63.4 * sight_bonus at gamma 0.99, H 100).
  * Torch threads come from the config (default 1).
* **Evaluator** (`evaluate.hpp`). Input: a policy (snapshot, heuristic, or untrained network), a start-set file, an opponent, an eval eps, and an optional trace directory.
  * Per-episode CSV: start id, parity (per slot, BFS distance mod 2 on a bipartite map, `-` on a non-bipartite borderless map), captured, T, type, cycle, plus the cooperation measures (interception, sandwich, bunching fraction). `cycle` is 1 when the episode timed out and some (pac, ghosts) configuration repeated, detected with a hash set per episode.
  * Summary row: capture rate, RMST, median T.

## Applications (`src/app/`)

| Executable | Purpose |
|---|---|
| `pm_starts` | generate and verify start-set files |
| `pm_ptable --map M` | build or verify the P5 table and its golden file |
| `pm_baselines --map M --opp P --starts F --eps-grid ...` | G0-G5 x eps on a start set, written to CSV |
| `pm_exact --map M --mode eval\|ropt\|disc ...` | exact computations |
| `pm_train --config C [--set key=value] [--overwrite]` | training; refuses a used output directory unless `--overwrite`; `run.txt` records `git_commit` (marked dirty for uncommitted sources), `source_digest` and the build's own commit and digest |
| `pm_eval --policy snapshot:PATH\|heuristic:G5:0.3\|untrained:ARM[:SEED][:dist][:ego] --map M --opp P --starts F --eps E --out O [--traces DIR]` | evaluation; `snapshot:PATH` builds a 6- or 7-plane network and the allocentric or egocentric encoder from the snapshot's `obs_spec` (old 6-plane snapshots load unchanged); `untrained:...` is 6-plane allocentric unless `:dist` and/or `:ego` are appended, in either order (e.g. `untrained:vdn:0:dist`, `untrained:vdn:0:ego`, `untrained:vdn:0:dist:ego`) |
| `pm_imitate --labels FILE --config C` | gate G2: supervised imitation of the discounted optimum, reported on held-out states and by execution on the validation starts |

## Oracle imitation (`src/exact/sim_table.hpp`, `src/exact/oracle_data.hpp`, `src/rl/oracle_imit.hpp`)

Additive: no existing code path uses these files, and `pm_train`, `pm_eval`, `pm_imitate` are unchanged.
Protocol: `results/imit/PROTOCOL.md`.

* `SimTable`: guaranteed capture time of the **simultaneous** game for k = 2, `T(s) = 1 + min over joint ghost
  actions of max over the evader's options of T(next)`, built by Jacobi sweeps like `ForcedTable`. Two option
  sets (`EvaderSet`): `All` (every legal Pac-Man option) and `P5` (the support of P5, read from `p5_support()`).
  `sim_joint_eval` gives the optimal joint-action set `A*(s)` and the regret of each joint action. Tables are
  n^3 uint16 and are cached on disk (`<map>.<sha12>.<all|p5>.simtable`), never committed.
* `OracleDataset`: labelled states of one map (half visited by the oracle policy against P5 from protocol-R
  starts, half uniform over the forced states), with a held-out flag (0 trained on, 1 held out and its
  position never trained on, 2 held-out draw whose position is also a training state: not trained on, reported
  separately); `oracle_rollout` runs the oracle policy with the evaluator's draw order.
* `ImitModel`: the decentralized head (a `Learner` with the Shared or Independent layout; the policy is the
  product of the ghosts' softmaxes over their legal actions) and the joint head (`JointNet`: the same encoder
  on both ghosts' observations, 16 joint logits). Loss `-log sum_{a in A*} pi(a|s)`. Decentralized snapshots
  are ordinary `pm-snapshot-v1` files; joint snapshots have format `pm-imit-joint-v1`, which `pm_eval`
  refuses and `ImitEvalPolicy` runs in the existing evaluator. `OracleMonitorPolicy` wraps any ghost policy
  in the evaluator and counts how often its own actions, in its own episodes, are in `A*(s)`.
* Applications: `pm_oracle` (tables, statistics, state sets, oracle rollouts) and `pm_imit`
  (`train`, `states`, `episodes`); runner `scripts/run_imit.sh`, reports `scripts/imit_report.py`.
* Tests: `tests/test_exact_simtable.cpp`, `tests/test_rl_oracleimit.cpp`.

### Imitation diagnostics (`src/rl/imit_diag.hpp`; protocol `results/imitdiag/PROTOCOL.md`)

Additive and opt-in. With the default keys `pm_imit train|states|episodes` is bit-identical to before
(checked against the binary of the registered experiment: same `train_log.csv`, same config text).

* **Opt-in keys of `pm_imit train`** (also accepted by `pm_imit dagger`, except `eval_every`):

  | key | default | meaning |
  |---|---|---|
  | `arch` | `base` | `base`: conv s2, conv s2 (the registered encoder). `s1`: first conv stride 1, second stride 2 (the FC layer reads 32w x 10 x 15). `deep`: conv s1, conv s2, conv s2. |
  | `width` | 1 | channel multiplier w: the convs have 16w and 32w channels |
  | `fc` | 64 | width of the fully connected layer |
  | `eval_every` | 1 | measure the valid rates every N-th epoch and at the last one; the other epochs log -1 and are never selected as best.pt |

  Any non-default `arch` / `width` / `fc` builds an `ImitNetX` instead of the registered networks: the same
  per-ghost encoder shape with the chosen sizes and a plain linear head (4 outputs per ghost for `shared`,
  16 for `joint`; `independent` is refused). Its snapshots have format `pm-imit-x-v1` (fields `head`, `arch`,
  `width`, `fc`, `obs_spec`, `net_shape`); `ImitModel::load`, and so `pm_imit states|episodes|dagger`, read
  them; `pm_eval` refuses them. The config text of a run lists these keys only when they are set.
* **`pm_imit obsdiag`** (keys `maps`, `tables`, `out_dir`, `data_dir`, `labels`, `H`, `threads`, `golden_dir`):
  exact enumeration of every ordered non-terminal state with finite T of each listed map. `count_collisions`
  groups items by a key and reports the groups with no common acceptable action and the minimum number of
  errors of a deterministic function of the key. `ObsKeyTable` is a cheap key with the same partition as the
  hash of the full encoder output (`obs_input_hash`); the command checks this on the labelled states and
  fails if they disagree. `LabelStructure` counts the states whose `A*` is not a product set, where the
  per-ghost marginal argmax is not in `A*`, and where both ghosts share a cell but must act differently.
  Output: `obs_maps.csv`, `obs_collisions.csv`, `obs_check.txt`.
* **`pm_imit dagger`** (keys `train_set`, `data_dir`, `tables`, `out_dir`, `head`, `obs`, `arch`, `width`,
  `fc`, `seed`, `rounds`, `epochs0`, `lr`, `lr_final`, `round_epochs`, `round_lr`, `round_lr_final`, `batch`,
  `starts_per_round`, `eval_limit`, `eval_seed`, `init`, `labels`, `H`, `threads`, `golden_dir`): round 0
  trains on the labelled state sets (or loads `init`); each later round rolls the current greedy policy out
  against P5 from fresh protocol-R starts (streams `imitdiag-dagger-start-<map>` / `-env-<map>`, id =
  round * 10^6 + index; never a start of the set file's start files), labels every visited forced state
  with `A*(s)` (`make_oracle_sample`), adds it and continues training on the original trained states plus
  all added ones (streams `imitdiag-dagger-shuffle`, `imitdiag-dagger-t`, one per global epoch).
  Deterministic given the seed. Output: `dagger_log.csv` (per round), `dagger_bench.csv` (per round and
  map), `round_<r>.pt`, `last.pt`, `dagger.txt`.
* Runner `scripts/run_imitdiag.sh` (resumable; stages `d1 pool1 eval1 pool2 eval2 report`), tables
  `scripts/imitdiag_report.py`. Tests: `tests/test_rl_imitdiag.cpp`.

### Experiment M1: resumable runs, held-out exclusion, control (protocol `results/imitm1/PROTOCOL.md`)

Opt-in keys; without them `pm_imit train` and `pm_imit dagger` write the same files as before (checked: a
4-map DAgger run of the diagnostics repeated with the new binary gives the committed `dagger_log.csv` and
`dagger_bench.csv`).

| command | key | meaning |
|---|---|---|
| `train`, `dagger` | `resume=1` | `out_dir/ckpt.pt` (format `pm-imit-ckpt-v1`: every parameter tensor, the Adam state, a key=value text) is written after every epoch (and every DAgger round): to a temporary name, synced (fsync) and renamed; the checkpoint before it stays as `ckpt.prev.pt` and is used if `ckpt.pt` cannot be read (`checkpoint_fallbacks=K` in the txt file). A run started again with the same keys continues after the last finished epoch and gives the same log rows (but the seconds), DAgger states and model parameters as an uninterrupted run. The checkpoint stores the config text and refuses another one (also another `threads`). `train.txt` / `dagger.txt` get a line `resumes=N` and are written last (they mark a finished run). N is the number of lines of `out_dir/resumes.log`: one line per start that found a checkpoint, written when the start happens. |
| `dagger` | `resume=1` | also writes `out_dir/dagger_states.txt` after every collection (per round: its counts, then one line `map p g0 g1 t` per state). A finished run can be continued with a larger `rounds`; a `rounds` below what the checkpoint already holds is refused. |
| `dagger` | `exclude_heldout=1` | a visited state whose position (Pac-Man cell, the two ghost cells in any order) is a novel held-out state (flag 1) of the labelled set or a benchmark start is not added to the DAgger data; counted in the columns `skipped_heldout`, `skipped_bench`. |
| `dagger` | `control_of=DIR` `control_wait=SEC` | control without DAgger states: in round r it trains on the original states for the gradient steps the run in DIR made in round r (state count read from DIR's `dagger_states.txt`, else its `dagger_log.csv`). Waits up to SEC seconds for the reference, then exit status 3. Streams `imitm1-control-shuffle`, `imitm1-control-t` (seed, pass). |

Any of the three `dagger` keys adds the columns `steps, samples, skipped_heldout, skipped_bench` to
`dagger_log.csv`. `stop_after=N` (tests only) throws `ImitStopped` at the N-th stop point.
A resumed run makes one discarded forward and backward pass before its first gradient step
(`imit_warm_up`): without it, 8 of 70 resumes in a new process with 2 threads gave a model that differed in
the last digits; with it 0 of 80 (2 and 3 threads), and 0 of 40 with 1 thread without it.

* Runner `scripts/run_imitm1.sh` (resumable; stages `train decide eval report`; `--extend`; `--smoke`; one
  runner per work directory by a lock that the jobs inherit; a runner stopped by TERM / INT / HUP stops its jobs),
  tables `scripts/imitm1_report.py` (`decide`, `tables`). Tests: `tests/test_rl_imitm1.cpp`.

### RL initialisation from the imitation model (protocol `results/rlinit/PROTOCOL.md`)

Opt-in keys of `pm_train` (`src/rl/trainer.hpp`). With the defaults every output is bit-identical to the
trainer before the keys existed (checked against a binary built from the previous commit: `train_log.csv`,
`val.csv` and the snapshot tensors of `configs/smoke.cfg` runs are equal), and a default snapshot has the
bytes it always had.

| key | meaning |
|---|---|
| `net_width`, `net_fc` | network variant (`src/rl/net.hpp`): channels 16w / 32w and the FC width. `net_width=4 net_fc=256` is the body of the wide imitation network (1,391,749 parameters with the value head). |
| `combine=max`, `adv_scale` | `Q = V + beta (A - max_legal A)` with a fixed, stored scale beta (`adv_scale`). Every greedy choice (acting, the Double-DQN argmax, the evaluators) is the legal argmax of the raw advantage `A`, so it does not depend on `V` or beta. |
| `init=PATH` | `Learner::init_from`: a `pm-imit-x-v1` imitation network (conv1, conv2, fc copied; action logits become the advantage head; value head 0) or a `pm-snapshot-v1` snapshot. |
| `warmup_eps` | eps of the warm-up steps (default 1 = random actions, as before). |
| `calibrate=1` | at the end of the warm-up, the value head and beta are fitted in closed form (ridge least squares) to the real returns of the warm-up episodes (`src/rl/calibrate.hpp`); writes `calib.txt` and `snap_init.pt`. No gradient step; the policy is unchanged. |
| `calib_beta=floor` | beta = 0.005 / g by rule (g = the median gap between the two largest legal logits) and only the value head is fitted; the least-squares beta is only reported. Default `ls`: the clamped least-squares beta. |
| `freeze_trunk=1` | conv1, conv2 and fc are not trained (`requires_grad` off); only the value and advantage heads learn. The frozen-body control of the protocol. |
| `snap_at=LIST` | extra snapshots at warm-up + x joint steps, without validation. |
| `target=oracle`, `tables=DIR` | the target of the team value is the exact minimax value of the stored state and joint action (`oracle_joint_value`, from the P5 simultaneous-game table of the row's map). A control. |
| `behavior=PATH` | a frozen model (`ImitModel::load`) chooses every ghost action; the learner only learns. |
| `td_log=1` | `td_log.csv`: signed and absolute TD error per log row. |
| `ckpt_every=STEPS` | resumable run: `ckpt.pt` (format `pm-rl-ckpt-v1`: online and target networks, Adam state, replay buffer, counters, the 1000-episode window, log accumulators, config text) is written at the first episode end at or after each multiple of STEPS, with the temporary-name / fsync / rename / `ckpt.prev.pt` scheme of the imitation runs. The training streams are keyed by the episode number, so an episode end needs no stream state. A start that finds `ckpt.pt` continues and gives the same `train_log.csv`, `td_log.csv` and snapshot files as an uninterrupted run (1 thread; tested). A checkpoint of another config is refused; `run.txt` has `resumes=N`. |
| `lr=0` | accepted (logs TD errors of a fixed network). |

Snapshots (`pm-snapshot-v1`) get the optional fields `net_width`, `net_fc`, `combine`, `adv_scale` (written
only for a variant). `Learner::config_from_snapshot`, `ImitModel::load` (`pm_imit episodes`, policy
`imit:PATH`) and `make_eval_policy` (`pm_eval`, `snapshot:PATH`) rebuild the variant from them.

* Runner `scripts/run_rlinit.sh` (resumable; stages `speed gate wave1 wave2 eval report`, `extend`;
  `--smoke`; lock and signal handling as `run_imitm1.sh`), arms in `configs/rlinit_jobs.txt` on top of
  `configs/rlinit_template.cfg`, tables `scripts/rlinit_report.py` (`budget`, `episodes`, `gate`, `tables`, `extend-check`).
  Tests: `tests/test_rl_rlinit.cpp`.

## Tests (`tests/`)

A tiny harness: `CHECK(cond)` macros and a `main` that runs every registered test and returns nonzero on failure. Minimum tests:

* **Maze and rules:** maze statistics match `maps_tools/stats.json`; the legal mask is never empty, including on `branch_a` dead ends; capture covers same cell, swap, follow (no capture) and a staying Pac-Man; the call order of controllers does not matter.
* **Determinism and replay:** same seed gives the same trajectory; a trace replay is bit-exact; RNG golden values; P5 matches the research `p5_act`; the 1-thread and N-thread table builds give identical hashes.
* **Exact module:** exact evaluation reproduces the `stage0` CSVs.
* **Network and learners:** observation layout; parameter count; the dueling mean over legal actions; k=1 equivalence of the three arms; terminal targets equal r; finite loss.
