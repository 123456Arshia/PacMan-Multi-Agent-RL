# Design and roadmap: DQN ghosts in a C++ Pac-Man

> **Historical document, November 2026.** This is the first proposal, written before the code. The Qt game it describes is not part of this repository. The [overview](../README.md) and the [tour of the C++ code](CPP.md) describe the finished project.

Status: **proposal for review, nothing below is implemented yet.** Numbers marked *measured* come from runs in the
cloud environment (see `docs/CLOUD_ENVIRONMENT.md`); everything else is a plan or an estimate to be checked.

## 1. Direction

The ghosts are the learning agents. Several ghosts learn to navigate the maze, pursue Pac-Man and capture him, and we
investigate whether useful coordination emerges. Pac-Man is **not** learned in the first phases (see section 5). The
README currently describes the opposite (a learned Pac-Man) and still says "C++17"; both need correcting (Stage 1).

## 2. State of the existing code (`dq 2.cpp`, 214 lines)

| Component | Reusable? | Findings |
|---|---|---|
| `NetworkImpl` (Linear-ReLU-Linear, 30 hidden) | Yes, as a starting point | Fine. Needs configurable depth/width and a const-ref `forward`. |
| `ReplayMemory` | Rewrite | `erase(begin())` is O(capacity) per push at 100k; `sample()` shuffles the whole index vector on every call and builds a fresh `random_device` each time (not seedable, so runs are not reproducible); stores a `{1,N}` tensor per state, which is the source of the crash below; no `done` flag. Tuple order in `push` (state, next, action, reward) differs from the order documented in `sample` (state, action, next, reward); it only works because `update()` destructures positionally. |
| `Dqn::learn` | Rewrite | **Crashes at runtime** (*measured*): states are stacked to `{B,1,N}`, so `gather` receives a 2-D index for a 3-D tensor. No target network, no terminal handling (always bootstraps), single network used for both prediction and target. |
| `Dqn::select_action` | Rewrite | Samples from `softmax(Q*100)`; the comment says epsilon-greedy, the code is not. Almost greedy from step 0, so little exploration; no evaluation (argmax) mode. |
| `Dqn::update` | Rewrite | Stores `last_reward_` (the previous call's reward) with the transition; the reward just received is the one that belongs to `last_action_`. This is a one-step reward misattribution. |
| `GameEnvironment` | Replace | Not a Pac-Man environment: no maze or walls, no ghosts, no `reset()`, no episode end. Player starts at `(width,height)`, outside the grid (*measured*: start cell (5,5) on a 5x5 grid). Moves are unbounded (x reached -1.4 after 12 left moves, *measured*). `if (player_x_ > 0, player_y_ == goal_y_)` is a comma operator, so the bounds test is ignored (GCC warns). Reward is "same row/column as goal and moving along it", not "reached the goal" or "got closer"; no reward in 80 scripted moves (*measured*). `rand()` is unseeded. |
| Build / structure | Missing | No `main()`, no `CMakeLists.txt` (README mentions both), filename contains a space, headers `<numeric>`, `<algorithm>`, `<tuple>`, `<cstdlib>` only arrive transitively through torch. |
| Save / load / eval / rendering | Missing | None exist. |

The unmodified file **compiles and links** against LibTorch (*measured*). LibTorch 2.15 **requires C++20**
(its CMake config forces it), so the project must set `CMAKE_CXX_STANDARD 20`.

## 3. Architecture: simulation, learning, evaluation and rendering stay separate

```
sim/           pure C++20, no torch, no Qt: maze, rules, scripted policies, deterministic RNG
rl/            torch: observation encoder, replay buffer, DQN agent(s), trainer, evaluator, checkpoint I/O
ui/            Qt 6 Widgets: draws a GameState (+ optional per-ghost Q-values); no torch except in `play`
third_party/   qt-pac-man (MIT): the Qt game window, sprites and maze file format, vendored unmodified
app/           train, eval, play (UI) executables
tests/         unit tests (GoogleTest, available through apt)
maps/ configs/ checkpoints/ results/
```

* `sim` never includes torch or Qt. It exposes `reset(seed)`, `step(actions) -> {reward, done, reason}`, `state()`.
* `rl` depends on `sim`. `ui` depends on `sim` (and receives Q-values through a plain struct). Neither depends on the other.
* `train` and `eval` do not link Qt, so training runs without drawing any frame. `play` links everything. CMake option `BUILD_UI`.
* **The vendored Qt game is the visual layer, not the training environment.** Its rules, timing and drawing are fused (every object is a `QGraphicsPixmapItem` moved by its own `QTimer`), so it cannot run faster than real time. Training uses `sim`; the Qt view draws `sim`'s `GameState`, and the ghosts' direction choice in the UI is the learned policy instead of upstream's `chase_strategy`. `sim` reuses upstream's maze file, `(row, col)` indexing and sprites, but its movement **deliberately differs** (upstream moves 1 pixel per 10 ms timer tick with momentum, a cage and release timers; `sim` moves whole tiles in synchronous steps, section 4). The UI therefore never calls upstream's `Ghost::move`, `Pacman::move`, timers or collision code; it only draws `sim` snapshots, interpolating sprites between tiles.
* Qt and LibTorch coexist in one process and one translation unit when the code that includes both is compiled with `QT_NO_KEYWORDS` (verified: `ui/torch_qt_probe.cpp`, see `ui/CMakeLists.txt`).
* The same code runs headless in the cloud (`QT_QPA_PLATFORM=offscreen` and `QWidget::grab()`) and interactively on a local machine.

> **Superseded in part (2026-11-08):** `docs/EXPERIMENT_PLAN.md` revises sections 4-9 for the first experiments (H = 100, no step cost, per-slot teammate planes, a lighter CNN, `loops_a` against a minimax evader). Where the two disagree, the experiment plan wins; its section 3.5 lists every difference.

## 4. Game rules (the simulator contract)

These rules define `sim`. The UI renders `sim` state; it does not run upstream's movement or collision code (section 3).

* **Maze**: the vendored 20x29 `map.txt` (H=20 rows, W=29 columns; tensors are row-major `[C, 20, 29]`). Fixed maze, so the network may learn its layout. The classic 28x31 maze is a later, separate experiment.
* **Gate and cage (v1)**: the gate `(8,14)` and the 10-cell cage (rows 9-10, columns 12-16) are **walls for every agent**. All agents live on the 286-cell component that contains Pac-Man's start. Default ghost starts are the corridor cells just above the gate, `(7,12) (7,13) (7,15) (7,16)`; random starts are drawn from the 286 cells. (Releasing ghosts from the cage would need a per-ghost released flag and countdown in the observation; deferred.)
* **Time**: one logical step is one joint decision. All agents observe the same state `s_t`, all choose, then all moves apply at once. Controllers are never called in a sequence that lets one see another's move.
* **Ghost actions**: up, down, left, right; moves into walls are **masked** (a ghost always moves, as upstream ghosts do). A 5th action `STAY` is a config ablation (`ghost_stay`), off by default.
* **Pac-Man actions**: up, down, left, right, or `STAY`; scripts choose among legal ones.
* **Capture**: after the simultaneous move, any active ghost on Pac-Man's cell, **or** any ghost and Pac-Man that swapped cells. Starts never put a ghost on Pac-Man's cell. Unit tests: same cell, swap, follow (no capture), move into a staying Pac-Man.
* **Parity**: the maze graph of every bordered map is bipartite. With ghosts always moving, the ghost-Pac-Man distance parity only changes when Pac-Man stays. Evaluation logs record each start's parity and report results per parity. Borderless maps (wrap-around, `src/sim/maze.hpp`) are non-bipartite when a cycle winds through the horizontal wrap edges an odd number of times (29 columns are odd); there the parity is not invariant, the log writes `-`, and no parity breakdown is made.
* **Episode ends**: `CAPTURE` (terminal, ghosts succeed) or `TIMEOUT` at `H = 500` steps (**terminal failure**: the task is "capture within 500 steps", and remaining time is in the observation, following Pardo et al. 2018). If capture and the deadline happen on the same step, `CAPTURE` wins. The end reason is recorded.
* **Pellets and power pellets**: off in v1. No Pac-Man script reads pellets, so the pellet plane is all zeros. If pellets are enabled later: eaten on arrival, `4` cells count as ordinary pellets, and a `PELLETS_CLEARED` ending is added.

**Measured on this maze** (Python prototypes, two independent implementations that agree exactly; `experiments/2026-11-08_proposal_v1_checks/`). These runs started ghosts in the cage with the gate open to them, unlike the v1 rule above, so Stage 2 re-measures them in the C++ simulator:

* Pac-Man's graph: 286 cells, cycle rank 31, no dead ends, diameter 43.
* **One ghost can never catch the *flee* script** (greedy chaser 0/200; exact analysis by a reviewer: 0 of 81,510 starts, for any ghost policy). This is a property of the maze and rules, not a learning failure. One ghost catches stationary and random-walk Pac-Man every time (median 19-27 steps).
* Independent greedy chasers against flee: 2 ghosts 91% (fixed start) / 69% (random start); 3 ghosts 98% / 89%; 4 ghosts 100% / 87.5%. Two greedy ghosts tend to follow the same shortest path and bunch up instead of cutting Pac-Man off (one prototype diagnostic, implementation B only, cage starts, against flee: same cell in 68-85% of steps; not in the stored results, re-measured in Stage 2).
* Consequence: the myopic flee script is weak enough that independent greedy chasing already wins most episodes with 3-4 ghosts. The room for learned coordination is mainly **2 ghosts, random starts, and capture time**. A stronger evader (lookahead flee that anticipates the ghosts' next moves and swap risk) is needed before 3-4 ghost results can show coordination.

## 5. Pac-Man control

All Pac-Man controllers are scripted, fixed within an experiment, and **memoryless**: their action distribution depends only on the current state (positions and t), with fresh seeded random draws and fixed tie-breaking.

| Controller | Rule | Used for |
|---|---|---|
| stationary | always STAY | Stage A (pipeline check) |
| random | uniform over legal moves and STAY | Stage B (one ghost) |
| flee | the legal move or STAY that maximises BFS distance to the nearest ghost's current cell; ties random | Stage C (2 ghosts) and the flee column of the necessity curve (section 11, K = 2-4). **Never with one ghost: 0% by construction** |
| flee-2 | flee with one step of lookahead over the ghosts' possible replies, avoiding swap risk | the harder evader for 3-4 ghosts (to be measured in Stage 2) |
| human (W/A/S/D) | buffered key, applied at the next step | demo only, outside the observation contract, never reported |

Any future script that uses heading or memory must add that state to the observation (section 6).

## 6. What a ghost observes

**Observation `obs_v1` for ghost i** (the whole board is visible; see the contract below for what a single ghost cannot tell apart):

| Part | Contents |
|---|---|
| Spatial `X_i`, `[5, 20, 29]` | walls (1 = wall, including gate and cage); Pac-Man (1 at his cell); this ghost (1); teammates (count of other active ghosts per cell / 3); pellets (zeros in v1) |
| Context `u_i`, 11 values | ghost slot one-hot (4); `N/4` (active ghosts); `(H - t)/H` (remaining time); Pac-Man's last move one-hot (5: up, down, left, right, none) |

Pac-Man's last move is not needed by the memoryless scripts, but it keeps the observation Markov if a heading-based script is added. It costs 640 parameters.

**Observation contract.** The active ghosts' observations taken together (the 5 planes plus `u_i` for every active slot) are a sufficient state as long as the simulator's next state, reward and termination depend only on: the passability table; Pac-Man's cell and last move; each active ghost's cell (slot fixed for the episode); `t`; the team size; and fresh i.i.d. random draws. The simulator must not keep headings, pixel offsets, cage release timers, ghost modes, power timers, or Pac-Man memory. Adding any of these means extending the observation first. A single ghost's observation is **not** a sufficient state on its own: teammates appear as anonymous counts, while their slot-conditioned policies are not anonymous. VDN's `Q_tot` conditions on all `o_i`, so its target is Markov; the per-ghost targets of `shared_iql` and `independent` are not, and that is part of what those controls measure.

**No shortest-path features in the observation.** "BFS direction to Pac-Man" would turn the ghost into a scripted chaser with a neural wrapper and blur learned versus scripted behaviour.

## 7. Network: shared CNN with a dueling head

One network `q_theta`, shared by all ghosts, outputs four **action utilities** per ghost (not probabilities: no softmax).

| Layer | Output | Parameters |
|---|---|---:|
| Conv 3x3, 5 to 16, stride 1, pad 1, ReLU | 16 x 20 x 29 | 736 |
| Conv 3x3, 16 to 32, stride 2, pad 1, ReLU | 32 x 10 x 15 | 4,640 |
| Conv 3x3, 32 to 32, stride 2, pad 1, ReLU | 32 x 5 x 8 | 9,248 |
| Flatten, concatenate `u_i` (11) | 1,291 | |
| Fully connected 1291 to 128, ReLU | 128 | 165,376 |
| Value head 128 to 1 | 1 | 129 |
| Advantage head 128 to 4 | 4 | 516 |
| **Total** | | **180,645** |

With the proposal's 6-value context the total is 180,005, confirmed by LibTorch (*measured*); the 5 extra context values add 640.

* Dueling combination over **legal actions only**: `q(o,a) = V(o) + A(o,a) - mean over legal b of A(o,b)`.
* Batching: the active ghosts of a step form one batch `[N, 5, 20, 29]`, giving `[N, 4]` utilities. Sharing weights does not force identical actions, because each ghost's input differs (position, slot one-hot).
* Measured cost of one training update (B = 64 joint transitions x 4 ghosts, 6-value-context network; `experiments/2026-11-08_proposal_v1_checks/bench_log.txt`): **85 ms with 1 thread, 57 ms with 2, 34 ms with 4**. At one thread that is roughly 500-950 times a learn step of the small MLPs benchmarked earlier (`docs/CLOUD_ENVIRONMENT.md`), so budgets in section 9 are planned from these numbers. A compact MLP stays a planned comparison.

## 8. Multi-ghost learning: shared VDN, with controls

**Primary method: Value Decomposition Networks (VDN, Sunehag et al. 2018) over the shared network.** The team value is the sum of the active ghosts' utilities:

`Q_tot(o, a) = sum over slots i of m_i * q_theta(o_i, a_i)`, with `m_i = 1` for an active slot.

Why VDN first: it matches the single team objective, works with one shared network and a variable team size (1-4 slots), has a simple aggregation, and with one ghost it reduces exactly to plain DQN, so Stage A validates the same code path. Its limit is the additive assumption; QMIX (Rashid et al. 2018) is the later comparison if results show that limit matters. A centralised joint-action DQN (4^4 = 256 outputs) is feasible but not chosen, for modularity and configurable team size.

**Learned control arms** (same network, reward, budget and seeds; selected by config `method = vdn | shared_iql | independent`):

* `shared_iql`: the same shared network, but each ghost is trained on its own target with the team reward (no summation). **This is the control that isolates the value decomposition.**
* `independent`: one network per ghost (independent Q-learning), to measure what weight sharing contributes.
* With one ghost all three are the same algorithm, which is a unit test.

## 9. Learning rule and training loop

**Team target (Double DQN, van Hasselt et al. 2016):**

* `a_i* = argmax over legal actions at s_{t+1} of q_theta(o_{t+1,i}, a)` (online network chooses).
* `y = r_t + gamma * (1 - d_t) * sum_i m_{t+1,i} * q_theta-(o_{t+1,i}, a_i*)` (target network evaluates).
* `Qhat = sum_i m_{t,i} * q_theta(o_{t,i}, a_{t,i})`; loss = mean Huber(`Qhat - y`); `y` carries no gradient.
* `d_t = 1` on `CAPTURE` and on `TIMEOUT`. For terminal samples the next-state evaluation is skipped (`y = r`).
* Implementation rule: use `torch::where` for inactive slots and terminal rows, never multiply a `-inf`-masked tensor by 0 (that produces NaN). Assert the loss is finite.

**Reward (one team reward, never multiplied by the number of ghosts):** `+1` on capture, `-0.001` on every other step. Potential-based shaping (Ng et al. 1999, `eta * (gamma * Phi(s') - Phi(s))`, `Phi` = minus the normalised maze distance from the nearest ghost to Pac-Man, with `Phi(s') = 0` for every terminal `s'`, CAPTURE and TIMEOUT, so the optimal policy is unchanged) is an **ablation only**, used if sparse reward is shown to block learning; it puts pathfinding knowledge into the training signal, so main results use the sparse reward. Note: with `gamma = 0.99` the optimised quantity is discounted reward, which favours fast captures; capture rate within 500 steps is reported separately.

**Replay:** one entry = one joint team transition. Store compact state, not tensors: positions of Pac-Man and ghosts for **both** `s_t` and `s_{t+1}`, Pac-Man's last move, `t`, actions, reward, active masks, end reason, and an observation-spec version. Observations and legal masks are rebuilt deterministically at sampling time (estimate: about 35-40 bytes per entry for the fields above, about 4 MB for 100,000, or about 70-120 bytes if pellet bitmaps are added later, versus 8.6 GiB for stored float maps). A test checks that a rebuilt observation equals the live one bit-for-bit.

**Exploration:** epsilon-greedy per ghost with independent draws; random actions are drawn from legal actions only. Epsilon goes from 1.0 to 0.05 over the first 100,000 joint transitions, then stays at 0.05. Evaluation uses epsilon = 0, plus a small-epsilon run (0.02) to expose deterministic loops.

**Initial configuration:**

| Setting | Value |
|---|---|
| Total budget per run | **300,000 joint transitions** (epsilon decay is the first third) |
| Warm-up | 5,000 joint transitions of random legal actions |
| Updates | 1 optimizer step per 4 joint transitions, about 73,750 per run |
| Batch | 64 joint transitions |
| Replay capacity | 100,000 joint transitions |
| Target network | hard copy every 500 optimizer steps (about 147 per run) |
| Optimizer | Adam; learning rate chosen from {1e-4, 3e-4, 1e-3} on Stage A validation starts, then fixed |
| Loss, clipping | Huber; gradient-norm clip 10 |
| Discount | 0.99 |

**Compute** (lower bound from the measured update times; environment stepping, replay sampling with observation rebuild, and acting not included): about 73,750 x 34 ms = 42 minutes per run with 4 threads, or about 2 hours for 4 seeds in parallel at one thread each (four concurrent 1-thread processes measured at 95-106 ms per update: 73,750 x 95-106 ms = 1.9-2.2 hours). Logs record environment steps and optimizer steps separately.

**Validation order:**

| Stage | Setup | Pass condition |
|---|---|---|
| A | 1 ghost vs stationary Pac-Man | toy-MDP test passes; at least 95% capture with capture time within 1.2x the BFS distance, on held-out starts, 5 seeds |
| B | 1 ghost vs random Pac-Man | beats random and untrained ghosts and approaches greedy on the same evaluation starts (greedy re-measured in Stage 2 under the v1 rules; the prototype's 100%, median 19-26 steps, used cage starts) |
| C | 2 ghosts vs flee; VDN vs shared IQL vs independent | beats greedy chasers at the **same** team size, re-measured by the C++ simulator under the v1 rules on the same evaluation starts (Stage 2; the prototype's 91% / 69% used cage starts and does not apply), on capture rate or capture time; gameplay shows complementary routes |
| D | 3-4 ghosts vs flee-2 | each team size trained and evaluated; generalisation to an untrained team size is a separate claim |

More pursuers alone is not coordination: comparisons are always at the same team size, against independent greedy chasers.

## 10. Save, load, evaluate

* `checkpoints/<run_id>/`: `model_*.pt`, `optimizer.pt`, `config.txt`, `meta.txt` (git commit, env step, epsilon, LibTorch version, `obs_v1`, network shape). Save/load/resume of model + Adam state is **already verified bit-exact** (smoke test).
* Loading asserts the observation spec and network shape match, so a mismatched checkpoint fails loudly.
* Configs are `key=value` files (no dependency; round trip verified). Results are per-episode CSV plus a one-line summary.
* `eval --checkpoint ... --pacman flee --episodes 500 --seeds eval` writes `results/<run_id>/eval_*.csv`.
* A LibTorch checkpoint written here (2.15) must be loaded by a compatible LibTorch locally. Pin one version in the README and in CMake.

## 11. Measuring success

**Primary:** capture rate within `H = 500` steps over 500 fixed evaluation starts per condition, with 95% Wilson intervals; paired comparisons on identical starts; at least 5 training seeds. Start lists are split into **train**, **validation** (hyperparameter and checkpoint selection) and **test** (reported numbers only). Each start's ghost-Pac-Man parity is logged, and results are broken down by parity (section 4). Deterministic evaluation (epsilon = 0) is complemented by epsilon = 0.02, and the fraction of timeouts that are repeating cycles is reported.

| Metric | Definition |
|---|---|
| Capture rate | captures / episodes |
| Time to capture | median and IQR over captured episodes, **plus** restricted mean time with non-captures counted at `H` (avoids selection bias) |
| Return, length | team return and episode length per episode |
| Learning curves | capture rate vs environment steps, at least 5 seeds, mean and interval |

**Baselines (all labelled SCRIPTED, none learned):** random ghosts; greedy chase (each ghost follows the BFS path to Pac-Man's current cell, uses full pathfinding);
classic-style ambush (each ghost targets a different tile, such as Pac-Man's cell or a few cells ahead of him); untrained network (random init) as a control.
A learned policy is only credited with "learning" if it beats random and the untrained network, and its behaviour is described next to the scripted ones.

**Cooperation measures (behavioural evidence, not assumed):**

1. **Necessity curve**: capture rate against number of ghosts K = 1..4 versus flee and flee-2, for learned and scripted ghosts. K = 1 against flee is 0% by construction (section 4), so the informative comparisons are learned vs greedy at K = 2, 3, 4.
1a. **Bunching**: fraction of steps where two or more ghosts share a cell (greedy chasers vs flee, K = 2: 68-85% in one prototype diagnostic with cage starts, not stored; re-measured in Stage 2). Learned coordination should lower it.
2. **Teammate blinding**: evaluate with teammate planes zeroed. A large drop shows the policy uses teammate information.
3. **Pincer rate**: fraction of captures where at least two ghosts are within distance d of Pac-Man and approach from different neighbouring cells; also mean pairwise ghost distance over time. Compared against greedy chase (all ghosts converge).
4. **ID swap and cross-play**: permute ghost IDs at test time, and pair ghosts from different training seeds. A collapse means co-adapted conventions; no change means interchangeable behaviour.

## 12. Demonstration interface (Qt 6)

Layout: maze view, a per-ghost decision panel, and a metrics panel. Everything shown comes from the running simulation or from files in `results/`.

| Need | Plan |
|---|---|
| Watch agents move | maze rendering from `GameState`; per-ghost bars of the four action utilities, labelled "utility (VDN, not a calibrated value)", plus the team value `Q_tot`; chosen action highlighted, illegal actions greyed out, "random (epsilon)" vs "greedy" marked |
| Start, pause, reset, speed | Space, R, single-step, speed 0.25x to 16x, and a "turbo" mode with rendering off |
| Load a saved model | in-app checkpoint picker listing `checkpoints/`; shows commit, step, obs spec |
| Training vs evaluation | persistent banner: TRAIN (epsilon, replay fill, loss, learning on) vs EVAL (frozen weights, epsilon 0, no replay writes) |
| Metrics | live episode return, rolling capture rate with interval, episode length, learning curve |
| Compare with baselines | lockstep side-by-side: same seed, left learned, right scripted baseline; plus a results view drawn from `results/*.csv`, showing the file and git commit it came from |
| Pac-Man control | scripted controller selector, or a human with W/A/S/D (upstream's keys) |
| Headless | `QT_QPA_PLATFORM=offscreen` plus `QWidget::grab()` dumps frames; ffmpeg (installed) turns them into video |

Rendering reads state snapshots only, so the training loop is never blocked by drawing. No numbers on screen are hard-coded or invented.

## 13. Staged roadmap

| Stage | Deliverable | Exit criteria |
|---|---|---|
| 0 | Cloud environment (done, PR 1) | `scripts/check_env.sh` passes |
| 1 | Project skeleton: root `CMakeLists.txt` (C++20), split `dq 2.cpp` into `sim/` and `rl/`, GoogleTest, README corrected (ghosts, C++20, build steps) | `cmake --build` and `ctest` green; prototype pieces compile as libraries |
| 2 | Simulation core per section 4 (gate/cage as walls, capture with swap, masked ghost moves, Pac-Man STAY, terminal deadline), scripted Pac-Man (stationary, random, flee, flee-2) and ghost baselines (random, greedy, ambush), compact state, evaluation harness | unit tests (capture cases, parity, masks); determinism test (same seed, same trajectory); C++ baseline table matches the Python prototypes where the rules coincide; flee-2 measured; sim steps/s measured |
| 3 | Validated learner: CNN + dueling head, compact joint replay, Double-DQN team target, epsilon-greedy, trainer, checkpoint, eval; Stages A and B of section 9 | toy-MDP test against value iteration; rebuilt-observation and finite-loss tests; `vdn`, `shared_iql`, `independent` identical for one ghost; Stage A and B pass conditions on 5 seeds |
| 4 | Multi-ghost learning: Stages C and D, the three arms at equal budget, cooperation analyses | results table and curves with at least 5 seeds; written conclusion on whether learned ghosts beat random, untrained and greedy baselines at the same team size, and whether the cooperation measures show coordination |
| 5 | Interface (Qt): drive the vendored game view from `sim` state (headless first), controls, decision overlay, metrics, comparison mode | demo script runs from a committed checkpoint; screenshots and video produced in the cloud; interactive on a local machine |
| 6 | Packaging: reproduction script, final checkpoints, plots from CSVs, documentation | a fresh clone reproduces the headline numbers |

## 14. Decisions needed from you

1. ~~UI toolkit~~ **Decided: Qt 6.** Base: `blueskyson/Qt-pac-man` (MIT), vendored in `third_party/`. Qt is in the environment's setup script.
2. ~~Maze, ghost count, Pac-Man, power pellets~~ **Decided (learning system v1):** vendored 20x29 maze; 1-4 ghosts; scripted memoryless Pac-Man; power pellets off; full visibility; shared CNN + dueling head, Double DQN, VDN (sections 4-9).
3. **Gate and cage.** v1 treats them as walls and starts ghosts above the gate. Releasing ghosts from the cage, as upstream does, would add release state to the observation. Confirm v1's choice.
4. **Ghost STAY.** v1: ghosts always move (as upstream). STAY is an ablation. Confirm.
5. **Local platform.** Which OS will you run the UI on? LibTorch versions and C++20 compiler requirements differ, and a checkpoint trained here needs a compatible LibTorch there.
