# Experiment plan: is there something for reinforcement learning to learn?

> **Historical document, November 2026.** This is the plan for the first experiments, written before they ran. They have since been completed. The [overview](../README.md) and the [tour of the C++ code](CPP.md) describe the finished project.

Status: **proposal for review. Nothing here is implemented and no learning has been run.**
Where this plan and `docs/DESIGN.md` sections 4-13 disagree, this plan wins. Section 3.5 lists every difference; everything not listed there is unchanged.

Evidence labels used throughout:

* **[measured]** computed in this repository's environment; code and tables are in `experiments/2026-11-08_feasibility/` (cited by sub-folder).
* **[verified]** read in the repository source, cited as `path:line`.
* **[source]** a published result. Primary texts could not be opened from this environment (the network policy blocks arxiv.org and publisher sites), so these were checked only against search-engine snippets and should be re-read before being quoted in a report.
* **[choice]** an implementation decision of this plan. **[hypothesis]** something the experiments must test.

This version incorporates a critical review: 27 serious findings, each challenged by a sceptic, 26 upheld.

---

## 1. Recommendation and main weaknesses of the current proposal

**Recommendation.** Run the first learning experiment with **two ghosts** on the loop map `loops_a`, against a **minimax evader** Pac-Man (P5), with a **100-step** deadline. Compare **Shared VDN**, **Shared DQN (independent targets)** and **Independent DQN**, all using Double DQN and a dueling head. Judge them against scripted ghost teams that are given the same tuned exploration noise as the learners, and against exact, privileged optima. Before any learning:
* build the simulator and reproduce the feasibility numbers below in it;
* show by supervised imitation that the network can represent the optimal policy for the learners' own objective;
* show that the sparse reward produces any learning signal at all.

**What E1 can and cannot show.** Learners train against one fixed opponent, so E1 tests whether learning finds a **better response to that opponent** than hand-written team rules do. It does not, by itself, test robustness. Two frozen test conditions measure that directly: a perturbed P5, and the exact exploitability of the learned policy (section 6.4).

| # | Weakness of the current proposal | Evidence |
|---|---|---|
| W1 | **One ghost cannot catch any fleeing Pac-Man** on every map with loops and no dead ends. This holds even for an optimal ghost that knows Pac-Man's policy, so one-ghost pursuit tests nothing learnable. | Exact solver: 1 ghost forces capture from 0 of 81,510 states on the vendored maze; capture probability exactly 0 against the flee scripts on 5 of 6 maps [measured: `solver/`, `solver_check/`] |
| W2 | **Three or four ghosts saturate at the proposal's H = 500.** The best heuristic captures 96-100% (k=3) and at least 99% (k=4) against the flee scripts on every map. At the adopted H = 100 this still holds on the corridor maps (0.99-1.00 against P3 on `loops_a`, vendored, `branch_a`), but not on the open maps (`arena_pillars` 0.81 / 0.90, `choke_rooms` 0.94 / 0.98 for k = 3 / 4). | `heuristics/tables_summary.md` (H = 500), `stage0/tables.md` Table C (H = 100) [measured] |
| W3 | **The flee scripts are weak.** On the vendored maze two independent BFS chasers already reach 72% against P3 (exact, H = 200). The lookahead flee P4 differs from P3 only when every Pac-Man option is within one step of a ghost; against optimal ghosts it gave bit-identical exact values to P3 on 4 of 6 maps. | `solver_check/`, `solver/REPORT.md` [measured] |
| W4 | **H = 500 is far longer than the task needs.** Two ghosts with perfect play force capture within at most 73 steps (Pac-Man commits first) or 76 (ghosts commit first) on the corridor maps. A 500-step deadline lets slow, uncoordinated pursuit look as good as interception. | `solver/REPORT.md`, `stage0/` [measured] |
| W5 | **The proposed network is about 4x more expensive than needed** (40 ms per update at k=2, 1 thread, against 10 ms for a lighter CNN), and nobody has shown that either network is big enough. | `calc/task2_tables.md` [measured] |
| W6 | **The observation is not a sufficient state for the per-ghost control arms** when k is at least 3: teammates were an anonymous count, while their policies depend on their slot. | Design review; fixed in section 3.2 |

The measurement that changes the plan: against **P5**, every deterministic scripted team scores **0%** on the vendored maze and **at most 34%** on `loops_a` (k=2, H=100). An optimal team that knows P5's policy scores **100%** on both maps within 100 steps (every vendored start by step 75; 0.992 by step 50 on `loops_a`).

| k=2, H=100, Pac-Man P5 | Scripted teams, epsilon = 0 | Scripted, randomised (reviewer check, to confirm) | Privileged optimum R-opt(P5) |
|---|---|---|---|
| `loops_a` | 0.344 (G1), 0.158 (G3), 0.156 (G5), 0.102 (G4), 0.094 (G2) | about 0.42-0.43 (G3/G5, epsilon about 0.4) | 1.000 |
| `vendored` | 0.000 (all of G0-G5; exact G2 0.0003) | not measured | 1.000 |
| `branch_a` (dead ends) | 0.732 (G5) | not measured | 1.000 |

**Sources.** `stage0/tables.md`.
* On vendored, a separate re-implementation of P5, the exact evaluator and R-opt (`stage0_check/`) reproduces three results: G2 vs P5 (0/500 simulated, exact 0.000269), G2 vs P3, and R-opt(P5) = 1.000. It shares the map contract and heuristics code (`heuristics/sim.cpp`) with `stage0/`.
* The `loops_a` and `branch_a` rows come from `stage0/` alone. There G2 and G5 are confirmed by exact policy evaluation in the same code (Table F); G1 = 0.344 is a single 500-episode simulation (Wilson 95% [0.304, 0.387]) with no exact or independent check.
* The randomised-heuristic figure is a reviewer's scratch measurement and is **not** in the evidence folder. Stage 0 re-measures it.

---

## 2. Verified repository facts and explicit assumptions

### 2.1 Present today [verified]

* **Prototype.**
  * `dq 2.cpp` has four classes: `NetworkImpl` :9-30, `ReplayMemory` :32-82, `Dqn` :84-160, `GameEnvironment` :161-214. It has no `main()`.
  * Training crashes in `Dqn::learn`: states are stacked to `{B,1,N}` at :69 and gathered at :109.
  * Moves are unbounded (:205-206), and a comma-operator bug sits at :185.
  * The stored reward is the previous call's (:128, :139). There is no target network and no done flag (:111-114). Action selection is softmax(Q*100), not epsilon-greedy (:100).
* **Environment check.** `env_check/`, `scripts/check_env.sh`, `docs/CLOUD_ENVIRONMENT.md`.
* **Toolchain.** LibTorch 2.15.0 CPU, Qt 6.4.2, g++ 13.3, CMake 3.28. The machine has 4 vCPUs (Xeon 2.3 GHz, AVX-512), 15.7 GiB RAM and no GPU.
* **Qt game and UI build.** `third_party/qt-pac-man/` is the vendored Qt game, unmodified and never built here. `ui/` has a CMake build, a capture harness and `torch_qt_probe`.
* **Docs and evidence.** `docs/DESIGN.md`, `experiments/2026-11-08_proposal_v1_checks/`, `experiments/2026-11-08_feasibility/`.

### 2.2 Not present [verified]

There is no C++ simulator of the contract, map loader, scripted policy, replay buffer, trainer, evaluator, root `CMakeLists.txt`, `sim/`, `rl/`, `app/`, `tests/` or GoogleTest. The README is out of date (C++17, a learned Pac-Man, a non-existent `pacman_game` binary).

### 2.3 What the displayed upstream game actually does [verified]

| Feature | Upstream behaviour | Source |
|---|---|---|
| Movement | 20 px tiles, 1 px per timer tick | `gameobject.h:21`, `pacman.cpp:62-92`, `ghost.cpp:90-159` |
| Speed | Pac-Man and Normal ghosts 10 ms per tick (equal speed); Panic 15 ms; Running 5 ms | `game.h:16-20` |
| Ghost turns | Only when tile-aligned; corridors followed; strategy consulted only at junctions with more than 2 exits; primary choice never reverses | `ghost.cpp:270-339, 597` |
| Pac-Man control | Buffered key never cleared (shadowed variable, `pacman.cpp:163`); mid-tile reversal allowed; stops only at walls; no stop key | `pacman.cpp`, `mainwindow.cpp:75-90` |
| Capture | Sprite overlap after each 1-pixel ghost move | `ghost.cpp:655-667` |
| Cage | Release at 0/200/400/600 ticks; one-way gate | `game.cpp:9,92`, `ghost.cpp:176-183` |
| Power balls | Panic all ghosts for 1000 ticks; an eaten ghost becomes Running | `pacman.cpp:104-120`, `ghost.cpp:659-665` |
| Win | Eat all 285 balls | `pacman.cpp:178-181` |
| Tunnels | None | — |
| Randomness | Unseeded `QRandomGenerator::global()` | `ghost.cpp:12, 205` |

**Scene construction** [verified]:
* `Game::Game` parses only the upstream map alphabet: lowercase `g`, exactly four ghosts, dereferenced unconditionally (`game.cpp:42-111`).
* It draws every `0` as a pellet and the gate as passable.
* All motion is driven by timers from `Game::start()`.
* The experiment maps use `G` and no pellets, so the upstream classes **cannot load them**.

Hidden state beyond grid cells: pixel phase, direction, buffered direction, ghost status, release and panic timers, animation frame (it changes the collision shape) and timer interleaving.

**Assumptions not checked:** that Qt's default `MaskShape` makes capture happen at opaque-sprite overlap (about 17 px centre distance), and that timer interleaving is effectively arbitrary.

### 2.4 Consequence

A **new tile-synchronous simulator** is the only definition of the game [choice]. The Qt UI is a new replay view that reuses only the vendored sprites (section 6.6). Upstream mechanics cannot leak into training, and rendering speed cannot change the task.

---

## 3. Environment, observation and network specifications

### 3.1 Environment contract (one definition for training, evaluation and display) [choice]

| Item | Specification |
|---|---|
| Joint step | State s_t, then every agent observes s_t, then all choose simultaneously, then all moves apply at once, then capture is checked, then t increases by 1. No agent sees another's choice for the same step. A unit test permutes the controller call order and checks identical outcomes. |
| Speeds | At most 1 cell per step for everyone. No sub-cell movement, momentum, cooldowns or action repetition. |
| Ghost actions | {up, down, left, right}. Moves into walls are masked. A ghost always moves; reversing is allowed; there is no STAY. Every free cell has at least 1 legal move. On every candidate map except `branch_a` every cell has at least 2. `branch_a` has 23 dead-end cells where the only legal move is to reverse, so masking, the dueling mean over legal actions, greedy selection and epsilon-greedy must all work with a single legal action (unit test on a `branch_a` dead end). |
| Pac-Man actions | {up, down, left, right, STAY}, legal moves only (scripted). |
| Ghost-ghost | Ghosts may share cells and pass through each other; they never block one another. |
| Capture | After the joint move: some ghost on Pac-Man's cell, **or** some ghost and Pac-Man swapped cells. Without the swap rule Pac-Man could pass through ghosts. |
| Special tiles | Walls only. Vendored maze: gate and cage are walls. No tunnels, wrap-around, pellets or power pellets. |
| Starts (protocol R) | Pac-Man and each ghost uniform over the free component. The whole tuple is resampled until every ghost is at BFS distance at least 8 from Pac-Man; ghosts may coincide. |
| Episode end | `CAPTURE` (terminal) or `TIMEOUT` at t = H (terminal failure: the task is "capture within H"). CAPTURE wins a tie. Remaining time is in the observation (Pardo et al., ICML 2018 [source]). No artificial truncation in training; if one is ever introduced, that transition is bootstrapped, not marked terminal. |
| Horizon | **H = 100** [choice]. The optimal 2-ghost team captures every P5 start within 100 steps on `loops_a` and vendored [measured]. |
| Hidden state | None: the next state depends only on all agents' cells, t, and fresh random draws for Pac-Man's ties (section 6.6). All scripts are memoryless. |

**How the rules shape feasibility** [measured]:
* The maps are bipartite grid graphs. With equal speeds and no dead ends, one pursuer can never force capture.
* Two pursuers force capture against an evader that commits first on all six maps.
* If the evader may react to the ghosts' move, two ghosts still force capture on the corridor maps, but on the open maps only from 0.2-0.3% of states (close-range play becomes a guessing game).
* Dead ends make capture **easier**: on `branch_a` one BFS chaser caught the flee script P3 in 100% of 500 random-start episodes within 200 steps (H = 100 not measured for k = 1).

### 3.2 Observation for ghost i [choice]

| Part | Content |
|---|---|
| Plane 0 | walls |
| Plane 1 | Pac-Man |
| Plane 2 | this ghost |
| Planes 3-5 | teammates **by slot**, increasing slot order, skipping self (all-zero if the slot is inactive) |
| Context (6 values) | own slot one-hot (4), N/4, (H - t)/H |

Spatial tensor: `[6, 20, 29]`, row-major.

* **Sufficiency.** With teammates by slot, each single ghost's observation determines the full state, so no arm suffers from partial observability. The per-ghost targets of Shared DQN and Independent DQN still treat the teammate as part of a **non-stationary** environment: its policy changes during learning, and replayed teammate actions come from older epsilon-greedy policies. That is the independent-learner problem H2 and H3 probe.
* **Ghost count.** Inactive slots are zero planes; N/4 gives the count.
* **Identity.** Slots are fixed per episode. Permuting them at test time is an intervention (6.5), not an assumed symmetry.
* **Removed relative to DESIGN v1.** The pellet plane and Pac-Man's last move (all scripts are memoryless; re-add the last move if a heading-dependent script appears).
* **Information parity holds for inputs only.** Learners and scripted ghosts G0-G5 receive the same inputs: the map and all current positions. Learners, however, interact with P5 throughout training and so fit a response to it; G0-G5 are never tuned to P5. H1 therefore tests whether learning finds a better response to a fixed opponent than the scripted teams do. R-opt(P5) is the ceiling for that response, reached only by anticipating P5. The privileged references, R-opt(P) (knows the policy) and R-game (worst case over evaders), are reported separately and never called baselines.
* **Training vs execution.** No method uses centralised information beyond the joint observation. VDN's target uses the teammates' observations and actions from the same replay entry, which every ghost could see anyway.

### 3.3 What the action values mean (greedy vs long-term)

1. **Highest immediate reward.** Every move except a capturing one gives 0, so immediate-reward greed is undefined almost everywhere.
2. **A heuristic**, such as stepping along the shortest path to Pac-Man (G2). It needs no learning and ignores later consequences.
3. **Highest estimated discounted return** (DQN). `Q(s, a)` estimates `E[sum over k of gamma^k r_{t+k}]` when taking `a` now and acting greedily afterwards. With our reward that is `E[gamma^(T-1) * 1{capture by H}]`. Choosing `argmax Q` is not choosing the best immediate reward. In training, a random legal action is taken with probability epsilon.

**Why a good move can increase the distance (illustration).** Take an isolated 50-cell ring, like the left ring of `loops_a` (rows 1-18, columns 1-9: 2x18 + 2x9 - 4 = 50). The real map also has links to two other rings, which give extra escape routes.
* Pac-Man flees at speed 1. Ghost A trails 4 cells behind.
* Ghost B is 9 cells behind A on the same side: 13 cells from Pac-Man the short way, 37 the long way.
* **G2-style pursuit:** B follows A, all move at equal speed, and nobody is ever captured.
* **The interception:** B turns round. After the first joint step its BFS distance has *increased* from 13 to 15, but on the long arc the head-on closing speed is 2 (37 to 35). B meets Pac-Man after about 18-19 steps (same cell or swap).
* With gamma = 0.99 that is worth about 0.99^18 ≈ 0.83, against 0 for following. The right action increases the distance, and its value depends on events 18 steps later.

**What the reward tells the agent.** Only "capture" (+1) or nothing. No step receives "the correct move". Useful sequences must be discovered by exploration, and value must propagate back through bootstrapped targets.

**When DQN could learn it** [hypothesis]: exploration produces enough captures from interception-like configurations; the network can represent the policy (gate G2); targets stay stable; the opponent is stationary.

**What could prevent it, quantified** [estimate]:
* Randomly moving ghosts capture P5 in 0.6% of 100-step episodes on `loops_a` [measured: `stage0/`], one episode in about 170.
* The 5,000-step warm-up holds about 50 episodes, so about 0.3 expected captures. The high-epsilon phase (about 900 episodes) holds a handful.
* With a target copy every 2,000 joint steps (500 updates x 4), values propagate roughly one backup per copy. Reaching back 38 steps (the median forced capture time) would take about 76,000 joint steps even with ideal data.
* Other obstacles: non-stationarity from the other learning ghost; deterministic loops at evaluation; overestimation; too little capacity.

A policy that reduces distance has **not** necessarily learned cooperation: G2 reduces distance and fails 91% of the time against P5 on `loops_a`.

### 3.4 Network for the first experiment [choice]

"CNN-lite" with a dueling head:

| Layer | Output | Parameters |
|---|---|---:|
| Input | 6 x 20 x 29 | |
| Conv 3x3, 6 to 16, stride 2, pad 1, ReLU | 16 x 10 x 15 | 880 |
| Conv 3x3, 16 to 32, stride 2, pad 1, ReLU | 32 x 5 x 8 | 4,640 |
| Flatten, concatenate 6 context values | 1,286 | |
| Fully connected 1286 to 64, ReLU | 64 | 82,368 |
| Value 64 to 1 / Advantage 64 to 4 | 1 / 4 | 65 / 260 |
| **Total** | | **88,213** |

* **Outputs.** Four action utilities, `V + A - mean over legal actions of A`; values, not probabilities. Illegal actions are masked for selection only.
* **Cost** [measured for the same layers with 5 channels and 11 context values, 88,389 parameters]:

| Quantity | Measurement |
|---|---|
| Update (k=2, 64 joint transitions), shared | 10.2 ms at 1 thread; 21.7 ms each when 4 runs share the machine |
| Update, independent | 8.0 ms |
| Acting (2 ghosts) | 0.10 ms |
| Proposed DESIGN network (180,645 parameters) | 40.4 ms per update |
| Replay | 28 B per compact joint entry for k=2 (the `calc/replay_size.cpp` layout), so 2.8 MB per 100,000 per process; float observations for this observation would need 5.58 GB |

* **Is it big enough?** Tested by gate G2, not assumed.

### 3.5 Differences from `docs/DESIGN.md` v1 (everything not listed here is unchanged)

| Item | DESIGN v1 | This plan |
|---|---|---|
| Horizon | H = 500 | H = 100 |
| Step cost | -0.001 per step | none |
| Network | 180,645-parameter CNN | 88,213-parameter CNN-lite |
| Teammate input | anonymous count plane | per-slot planes |
| Pellet plane, Pac-Man last move | included | removed |
| Primary scenario | vendored vs flee; Stages A-D | `loops_a` vs minimax evader P5; gates G1-G5 (the stationary-Pac-Man stage becomes the k=1 sanity gate) |
| Ghost count | 1-4 | 2 first; 3-4, necessity curve and cross-play deferred |
| Ghost starts | above the gate | protocol R |
| Epsilon | 1.0 to 0.05 over 100,000 joint steps | unchanged (absolute, after the 5,000-step warm-up, identical in every run) |
| Learning rate | chosen on Stage A, one for all | per arm on `loops_a` vs P5 validation, equal search budget |
| Seeds / intervals | at least 5, Wilson | 10 per arm, seed-level intervals (6.5) |
| Baselines | random, greedy, ambush, untrained network | G0-G5, each with a validated exploration rate, plus the untrained network; privileged references R-opt, R-game, discounted optimum |
| ID swap | ghost-ID permutation | slot swap (6.5) |
| Q display | "utility (VDN, not a calibrated value)" plus Q_tot | unchanged |
| Parity breakdown | per start parity | unchanged (P5 can STAY, so parity can change) |

---

## 4. Reward specification

### 4.1 Default reward [choice]

One team reward per joint step, recorded **once per team transition**:

```
r_t = 1   if the joint move at step t captures Pac-Man
r_t = 0   otherwise (including the TIMEOUT step)
```

* gamma = 0.99 and H = 100.
* Return for a capture at step t is `gamma^(t-1)`; a timeout returns 0. Q targets therefore lie in [0, 1] (for VDN this applies to the team value, not to each ghost's utility).
* **No step cost.** At gamma = 0.99 a step cost of c = 0.001 provides only 9% of the incentive to capture one step sooner; the discount provides the rest [measured: `calc/task1_tables.md`].

| Outcome | Return (gamma = 0.99) |
|---|---|
| capture at t = 10 | 0.914 |
| capture at t = 20 | 0.826 |
| capture at t = 38 (median forced time, `loops_a`) | 0.689 |
| capture at t = 55 (maximum forced time, `loops_a`) | 0.581 |
| capture at t = 75 | 0.475 |
| capture at t = 100 | 0.370 |
| timeout | 0.000 |

* **Objective and metric differ.** Any capture within H is worth at least 0.37 more than a timeout. But the expected discounted return trades success probability against time, so it does **not** put reliability first: capturing with probability 0.6 at t = 10 (0.6 x 0.914 = 0.548) beats certain capture at t = 75 (0.475).
* The primary metric is the capture rate within H. R-opt maximises that rate without discounting, so it bounds the metric but is not the optimum of the learners' objective. The **discounted optimum** against P5 (section 7.1, gate G2) is computed and its capture rate reported as the reference for what this objective can reach.
* For comparison, the proposal's settings (c = 0.001, gamma = 0.99, H = 500) make a capture at step 300 worth -0.046 against -0.099 for a timeout: a gap of only 0.054 [measured].

### 4.2 Credit assignment

Every ghost learns from the same team reward, so a ghost that blocks an escape route while its teammate captures receives exactly the capturer's reward. That **states** the right objective. It does not mean each ghost **learns** which of its own actions helped.
* **Shared DQN** fits each ghost's value to the team return separately.
* **VDN** fits the *sum* of the ghosts' utilities to the team return, which can attribute value across ghosts.

Whether that helps here is hypothesis H2 (Sunehag et al. 2018 [source] report gains in gridworlds, together with weight sharing and role information).

### 4.3 Shaping (ablation E2 only) [choice]

```
r'_t = r_t + lambda * ( gamma * Phi(s_{t+1}) - Phi(s_t) )
Phi(s) = - |S(s)| / |V|   for non-terminal s;   Phi = 0 for every terminal state (CAPTURE and TIMEOUT)
```

* **Definitions.** `S(s)` is the set of cells Pac-Man reaches by BFS strictly before every ghost, from the current positions. `|V|` is the size of the free component (144 on `loops_a`). lambda = 1, and gamma is the same 0.99.
* **Why this potential.**
  * It measures containment at team level: two ghosts on one cell shrink `S` no more than one ghost does.
  * It handles any number of ghosts through the minimum over ghosts.
  * It uses maze distance and only the map and positions (no privileged information).
  * It moves when Pac-Man moves, which is noise the ghosts do not control.
  * "Minimum distance of the nearest ghost" was rejected because it rewards trailing and crowding.
* **Magnitudes.**
  * Holding `S` constant earns at most `lambda * (1 - gamma) = 0.01` per step, a small loitering bonus.
  * Shrinking `S` by 5 cells earns about 0.035.
  * The timeout transition earns up to `+lambda * |S|/|V|` because `Phi(terminal) = 0`, the convention policy invariance needs in finite-horizon episodes (Grześ, AAMAS 2017 [source]). That jump is logged separately.
* **What theory guarantees.** With `Phi(terminal) = 0` the optimal policies are unchanged (Ng, Harada and Russell 1999 [source]; for tabular learners equivalent to initialising Q with `Phi`, Wiewiora 2003 [source]). Nothing is guaranteed about learning speed, about which equilibrium a multi-agent system reaches (Devlin and Kudenko 2011 [source]), or about coordination.
* **A built-in control.** G3 and G5 greedily minimise this same `|S|` and score about 0.16 against P5 on `loops_a`; a shaped learner that beats them has learned more than the shaping heuristic.
* **Logging and checks.** Base reward and shaping are logged separately. Divergence checks for shaped runs apply to the **de-shaped** value (`Q' + Phi(s)`, or `Q'_tot + Phi(s)` for VDN), because shaped values legitimately reach [0, 2]. All evaluation uses the base reward.

---

## 5. Maps, opponents and experiment matrix

### 5.1 Maps (20 x 29; files in `experiments/2026-11-08_feasibility/maps/`) [measured: `maps_tools/stats.json`, `solver/REPORT.md`]

Forced-capture maxima are given as (a) ghosts commit first / (b) Pac-Man commits first. P5 is built from (b).

| Map | Structure | Cells / loops / dead ends / diameter | 2-ghost forced capture, max steps (a) / (b) | Role |
|---|---|---|---|---|
| `arena_pillars` | open room, 6 pillars | 462 / 394 / 0 / 43 | 0.2% of states / all, 55 | debug (k=1 pipeline) |
| `loops_a` | three 1-wide rings plus links | 144 / 4 / 0 / 46 | all, 55 / all, 55 | **train** (primary) |
| `loops_b` | `loops_a` with 19 cells changed | 151 / 5 / 0 / 46 | all, 51 / all, 50 | **test only** (new layout, same family); heuristic and R-opt(P5) values measured in G1 before test sets are frozen; no decision uses its learner results |
| `vendored` | upstream maze; gate and cage walls | 286 / 31 / 0 / 43 | all, 76 / all, 73 | test (held-out topology) |
| `branch_a` | 23 dead ends, one loop | 206 / 1 / 23 / 66 | all, 66 / all, 66 | test, diagnostic |
| `choke_rooms` | six rooms, 2-cell doors | 353 / 247 / 0 / 47 | 0.3% / all, 60 | later (k=3-4) |

### 5.2 Scripted Pac-Man policies (memoryless; full positions; one decision per step) [choice; definitions as in `heuristics/sim.cpp` and `stage0/stage0.cpp`]

| Id | Rule | Ties |
|---|---|---|
| P1 random | uniform over legal moves and STAY | — |
| P2 flee-geo | maximise the minimum Manhattan distance to the ghosts' current cells | uniform |
| P3 flee-bfs | as P2, maze distance | uniform |
| P5 minimax evader | maximise the guaranteed capture time `T(o) = min over joint ghost replies` of (1 if that reply captures, else 1 + forced time), from the exact k=2 solution where Pac-Man commits first | uniform |
| P5-eta (test only) | with probability eta = 0.1 per step, a uniform legal option (STAY included); otherwise P5 | — |

* **P5 is a privileged opponent**, which is legitimate for an opponent. It is not invincible: it assumes the ghosts react to its move, so ghosts that anticipate it (R-opt) capture 100% within 100 steps.
* **P4 is dropped**: it differs from P3 only in states where every option is adjacent to a ghost.
* **Building and identifying P5 tables:**
  * Tables are **not committed**. The simulator rebuilds each one when it loads the map (`loops_a` 6 MB in 0.2 s; vendored 47 MB in 2.3 s [measured]).
  * The build runs in synchronous sweeps: sweep t uses only entries set in earlier sweeps. In-place updates would give wrong, schedule-dependent times. 1-thread and N-thread builds must give identical tables (unit test).
  * Identifier: SHA-256 over a canonical serialisation. The header holds the map-file SHA-256, n and the solver version; then come uint16 little-endian T(p, a, b) for p = 0..n-1, a = 0..n-1, b = a..n-1, with 0 for terminal entries.
  * Golden values (sweep count; mean, median and max forced time over protocol R from `stage0/` Table D) and the hash are committed in `configs/p5_<map>.txt` and checked at every load.
  * The `loops_b` table and references are produced in G1.

### 5.3 Scripted ghost teams (same inputs and rules as the learners) [measured definitions]

| Id | Rule | Kind |
|---|---|---|
| G0 | uniform legal move | random |
| G1 | each ghost minimises Manhattan distance to Pac-Man | distance heuristic |
| G2 | each ghost steps along a shortest maze path | shortest-path pursuit |
| G3 | joint move minimising Pac-Man's safe region `|S|`, then the sum of distances | coordinated (Voronoi-style) |
| G4 | ghost 0 chases (G2); ghost j targets a cell j steps from Pac-Man, away from its nearest teammate | coordinated split |
| G5 | G3, falling back to "nearest ghost chases, others minimise `|S|`" when G3 makes no progress | coordinated |

* **Exploration for scripted teams.** Every rule G1-G5 is also evaluated with epsilon-perturbation: each ghost independently takes a uniform legal move with probability epsilon in {0, 0.1, 0.2, 0.3, 0.4, 0.5}.
  * Deterministic rules fall into permanent non-capturing loops against P5: on `loops_a` the rates of G2-G5 are flat from step 50 to step 500. Random moves break those loops (a reviewer's scratch check found G3/G5 at about 0.42-0.43 with epsilon about 0.4).
  * **The credible baseline** for E1 is the best (rule, epsilon) pair on the `loops_a` validation starts, then frozen.
* **G1 vs G2** differ only where walls matter. On `arena_pillars` their decisions never conflict, so they are not reported there as independent baselines. On the other maps they differ on 37-52% of steps.
* **Untrained network** (random initialisation, same masking) is evaluated on every condition as a control.
* **Team decision cost** [measured]: G3 0.4 µs at k=2; at k=4 0.5-9 µs depending on the map (0.52 µs on `loops_a`, 8.8 µs on `arena_pillars`). G0-G2 under 0.12 µs.

### 5.4 Experiment matrix (k=2 unless stated)

| Map / scenario | Feature | Pac-Man | k | Split | Capability tested | Feasibility at H=100 [measured unless noted] |
|---|---|---|---|---|---|---|
| `arena_pillars` | open room | P1 | 1 | debug | pipeline: learn to chase | G2 1.00 (H = 200 and 500; H = 100 not measured) |
| `loops_a` | rings | P1 | 1 | sanity gate G5 | single-ghost learning works | G2 1.00 (H = 200 and 500; H = 100 not measured) |
| **`loops_a`** | **rings** | **P5** | **2** | **validation + test starts** | **interception, long horizon** | **best deterministic heuristic 0.344; randomised about 0.43 (to confirm); R-opt 1.000** |
| `loops_a` | rings | P5-eta 0.1 | 2 | test | robustness to a perturbed opponent | to measure in G1 |
| `loops_a` | rings | P3 | 2 | test | held-out behaviour (collapse check only) | G3/G5 1.000 |
| `loops_b` | new layout | P5 | 2 | test | layout generalisation | to measure in G1 |
| `vendored` | many loops | P5 | 2 | test | topology generalisation | deterministic heuristics 0.000; R-opt 1.000 |
| `branch_a` | dead ends | P5 | 2 | test, diagnostic | transfer to traps | best deterministic 0.732 (G5); R-opt 1.000 |
| `choke_rooms` | rooms | P3 | 3-4 | later | door blocking | to measure |

**No curriculum in E1.** If gate G4 finds no learning signal, the fallback in 7.4 (outcome F) applies identically to every arm.

---

## 6. Fair comparison, ablations and evaluation protocol

### 6.1 The learning configurations [choice]

| | Independent DQN | Shared DQN | Shared VDN |
|---|---|---|---|
| Parameters | one network per ghost (2 x 88,213) | one network (88,213) | one network (88,213) |
| Slot one-hot | present (constant per network) | yes | yes |
| Learning reward | team reward | team reward | team reward |
| Replay | one joint buffer; each network trains on its own ghost's entries from the **same** sampled joint batch | one joint buffer; both ghosts' entries of each sampled joint transition | one joint buffer |
| Target per ghost | `y_i = R_t^(m) + gamma^m (1-d) Q_i^-(o'_i, argmax over legal a of Q_i(o'_i, a))`, 3-step return (see below) | same, shared network | — |
| Team target | — | — | `y = R_t^(m) + gamma^m (1-d) sum_i Q^-(o'_i, argmax over legal a of Q(o'_i, a))` |
| Loss | `(1/B) sum_b (1/n) sum_i Huber(Q_i(o_i,a_i) - y_i)` | same | `(1/B) sum_b Huber(sum_i Q(o_i,a_i) - y)` |
| Target network | hard copy every **100** updates per network (400 joint steps) | same | same |
| Exploration | epsilon-greedy over legal actions, independent per ghost | same | same |
| Terminal | `d = 1` on CAPTURE and TIMEOUT; next-state values skipped with `torch::where` (never `0 * -inf`) | same | same |

* **3-step returns** (added after gate G5, identical in every arm): `R_t^(m) = sum over j < m of gamma^j r_{t+j}`, where m = 3, or fewer if the episode ends (CAPTURE or TIMEOUT) or the replay window ends first. The bootstrap uses `gamma^m` and the state m steps later. This is the standard uncorrected n-step return: exploratory actions inside the window are not reweighted. With n = 1 the code reproduces the one-step learner bit for bit.
* **Why these settings changed** [measured: G5 study, about 31 runs]. One ghost against a random Pac-Man, a task the shortest-path rule solves 100%, reached only 0.49 / 0.61 validation capture at 200k joint steps with 1-step targets and a target copy every 500 updates. Value spreads back about one backup per target copy, which was too slow for the sparse reward. With 3-step returns and a copy every 100 updates, four seeds reached 0.98-0.99 at 200k. Two independent reviews found no bug: 1,488 checks of the learning math against a float64 reference, and 21,000 stored transitions against an independent re-simulation.
* **Held constant in every arm:** Double DQN (online network selects, target network evaluates; van Hasselt et al. 2016 [source]) and the dueling head (Wang et al. 2016 [source]).
* **Two separated factors:**
  * *sharing*: Shared DQN vs Independent DQN;
  * *decomposition*: Shared VDN vs Shared DQN.
  * Independent VDN is deferred.
* **VDN's assumption.** The team value is a **sum** of per-ghost utilities, so each ghost's own argmax gives the joint argmax and decentralised execution is exact. It cannot represent strongly coupled payoffs; QMIX (Rashid et al. 2018 [source]) is more expressive but still limited (Son et al. 2019 [source]).
* **Utilities are not individually identifiable.** VDN utilities can shift by opposite, slot-dependent offsets without changing the loss.
* **No movement constraint couples the ghosts**, so decentralised argmax never produces an illegal joint action.

### 6.2 What is held constant, what differs, what is only reported

**Held constant [choice]:**

| Setting | Value |
|---|---|
| Primary basis | number of **joint environment steps** |
| Update ratio | 1 update per 4 joint steps |
| Batch | 64 joint transitions |
| Replay | 100,000 |
| n-step / target sync | 3-step returns; hard target copy every 100 updates |
| Warm-up | 5,000 steps of random legal actions |
| Epsilon | 1.0 to 0.05 linearly over the first 100,000 joint steps after warm-up, then 0.05. Absolute and identical in every run, so a shorter run is an exact prefix of a longer one with the same seed. |
| Optimizer | Adam, gradient clip 10 |
| Learning rate | per arm, the best of {1e-4, 3e-4, 1e-3} by mean validation capture rate over the last 3 evaluations, averaged over 2 search seeds; the search runs **after** the pilot fixes the budget, at that budget, with the same budget for every arm |
| Shared across arms | architecture, maps, opponents, start-set files, evaluation rules |

**Necessarily different:** parameter count (Independent DQN has 2x); gradient computations per update (two networks on 64 samples each vs one network on 128); the loss form.

**Reported for every run:**
* joint steps, ghost transitions (2x joint), updates, batch size;
* online and target parameter counts;
* replay MB, wall-clock time and hardware;
* acting time;
* every hyperparameter-search run, including failures;
* the checkpoint-selection rule.

**Why equal joint steps.**
* Equal updates would be identical here (the ratio is fixed).
* Equal parameters would shrink the independent networks.
* Equal wall-clock would favour cheaper arms.
* Equal joint steps asks "with the same experience of the game, which method plays better?".

### 6.3 Budgets [choice, confirmed by the pilot]

| Item | Proposal | This plan | Counted per |
|---|---|---|---|
| Training steps | 300,000 | default 300,000 joint steps, fixed by the pilot (7.1, G4) | per run (one arm, one seed) |
| Training seeds | 5 | **10** | per arm; the seed is the unit of inference |
| Evaluation starts | 500 | 500 validation (`loops_a` vs P5 only) + 500 test per test map (`loops_a`, `loops_b`, vendored, `branch_a`); `loops_a` vs P3 and vs P5-eta reuse the `loops_a` test starts | per set |

* **Why 10 seeds, and what they can detect.** Learning curves vary strongly by seed (Henderson et al. 2018; Agarwal et al. 2021 [source]).
  * Ten seeds per arm detect an arm difference d with about 80% power only if the between-seed standard deviation of test capture rate is at most about d/1.33, roughly 0.075 for d = 0.1.
  * If seeds are bimodal (some learn, some do not), the SD can be several times larger. The SD is therefore **measured**, not assumed.
  * Every null result is reported with its minimum detectable difference at n = 10 (about 2.97 x SD x sqrt(2/10)).
  * If the pilot and learning-rate runs already show an SD above 0.1, the seed count is raised before the main runs.
* **Why 500 starts.** 500 evaluation starts give a per-checkpoint binomial standard error of at most 0.022.

### 6.4 Start sets, splits and generalisation [choice]

* **Start-set files.** Every evaluation set is a file of ordered (Pac-Man, ghost 0, ghost 1) tuples with a hash, frozen before any training.
  * **Validation** = the 500 `loops_a` starts on which `stage0/` measured the heuristics, exported to a file.
  * **Test sets** are drawn by protocol R from a separate stream per map. They are disjoint from validation, and their slot-swapped twins (p, g1, g0) are excluded as well.
* **Training starts.** Protocol R from each run's own stream, rejecting any `loops_a` tuple, or its slot-swapped twin, that is in the validation or test files.
* **Validation use.** Validation alone decides the learning rate, checkpoint selection (best of the evaluations every 25,000 joint steps; the final checkpoint is also reported), the heuristics' (rule, epsilon) and every evaluation epsilon (6.5).
* **Test conditions**, frozen before any test result is seen:
  1. `loops_a` vs P5 (primary);
  2. `loops_b` vs P5 (new layout, same family);
  3. vendored vs P5 (held-out topology);
  4. `loops_a` vs P3 (held-out behaviour, collapse check);
  5. `branch_a` vs P5 (diagnostic);
  6. `loops_a` vs P5-eta, eta = 0.1 (perturbed opponent);
  7. **Exploitability** of each final greedy policy on `loops_a`: the exact capture probability within H against the evader's best response to that frozen ghost policy, by backward induction with the existing evaluator (about 3 million states x 100 steps). The target is 1.0, because two ghosts force capture there even when they commit first.
* **Interpretation.** A new seed on the same starts is not generalisation. Only conditions 2, 3, 6 and 7 test generalisation or robustness, each in a different sense. Conditions 2-7 are **descriptive**: no significance claims.
* **Held-out conditions** report the heuristic chosen on `loops_a` validation, plus every heuristic's own score, labelled "selected on test, descriptive".

### 6.5 Metrics, uncertainty and cooperation evidence

**Per (arm, seed, condition), on the test starts with learning disabled:**
* **capture rate within H = 100 (primary)**;
* timeouts;
* median capture time among captures, never shown alone;
* **restricted mean time `RMST = mean of min(T, 100)`**;
* the fraction of timeouts that are deterministic cycles;
* results per start parity.

**Evaluation epsilon, symmetric for learned and scripted policies.**
* Every policy is evaluated at an epsilon chosen on validation from {0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5}; the primary comparison uses each policy's validated epsilon.
* Results at epsilon = 0 are also reported for every policy.
* Evaluation epsilon draws, like P5's ties, come from streams keyed by start id (6.6), so policies whose trajectories coincide see the same random numbers.

**Uncertainty:**
* Arm estimate: mean over the 10 seeds (also the interquartile mean).
* Intervals: 95% BCa bootstrap that resamples seeds, keeping each seed's episodes together (Agarwal et al. 2021 [source]), plus a Welch t interval for arm differences.
* H1 interval: also includes the baseline's own binomial variance on the paired test starts.
* **Holm correction** across H2 and H3.
* Thousands of episodes from one checkpoint are never treated as independent runs.

**Cooperation (k=2, always at the same team size):**

| Criterion | Definition |
|---|---|
| Interception | the capturing ghost approached head-on (moving opposite to Pac-Man's last move) or by swap, while the teammate was within 5 steps behind Pac-Man |
| Sandwich | in the last 5 steps before capture, Pac-Man lay on a shortest path between the two ghosts (`d(g1,p) + d(p,g2) = d(g1,g2)`) |
| Bunching | fraction of steps with both ghosts on one cell |
| Interventions (test only) | **teammate blinding** (teammate planes zeroed) and **slot swap** (exchange slot one-hots) |

* Reported for learned arms, heuristics and optimal-policy trajectories.
* **Limits.** These are proxies: a head-on capture can be lucky, and blinding changes the input distribution as well as the information.
* **Replays.** Three ordinary episodes, three failures and three successes per arm, drawn by a fixed seed, never hand-picked.

### 6.6 Reproducibility and the UI

* **RNG layout.**
  * Every consumer has its own stream: `SplitMix64(hash(purpose, run_seed, index))`.
  * Purposes: `train-starts` (index = episode), `eval-ties` (index = start id; P5 ties and evaluation epsilon, drawn in step order), `explore`, `replay-sample`, `net-init`.
  * Ranges use a fixed mapping (Lemire multiply-shift with rejection), never `std::uniform_int_distribution`, whose output differs between standard libraries.
  * So training starts depend only on (run seed, episode); evaluation randomness is identical across arms and heuristics while their trajectories coincide; and seed plus start id reproduce an episode on any compiler. A golden-file unit test fixes P5's choices for given keys.
* **Every run stores:**
  * config (key=value), git commit;
  * map-file hash, opponent version, P5 table hash, start-set file hashes;
  * all seeds;
  * validation and test CSVs.
* **Checkpoints.**
  * At every 25,000-step validation evaluation, an **evaluation snapshot**: online network(s) plus meta (commit, joint step, updates, epsilon, observation-spec version, network shape, LibTorch version). Loading checks the spec and shape.
  * Runs are **not resumed**: an interrupted run restarts from step 0 with the same seeds (runs take at most about 1.5 h).
  * If resume is ever added, it needs the target networks, Adam state, full replay contents and write index (2.8 MB), all counters, every RNG stream state and the current episode state, with a unit test that stop plus resume is bit-identical to an uninterrupted run.
* **Episode traces** (evaluation only):
  * a header: format version, run id, arm or policy name, checkpoint id, map and P5 hashes, k, slot order, start id and tuple, evaluation epsilon, RNG key;
  * per step: positions, **all agents' actions including Pac-Man's**, legal masks, per-ghost Q-values and Q_tot for VDN, base reward, shaping term;
  * a footer: end reason, capture step, capture type (same cell or swap).
  * **Replay check:** feeding the stored actions back into the simulator from the start tuple reproduces every position, reward and end reason bit-for-bit (unit test).
* **UI.**
  * A new `QGraphicsScene` (for example `ui/TraceScene`) that reuses only the `resources.qrc` pixmaps.
  * It never instantiates upstream `Game`, `Pacman` or `Ghost` and never starts their timers.
  * It draws walls from the simulator's passability grid (vendored gate and cage as walls, no pellets).
  * It places one sprite per agent at (col x 20, row x 20) of the trace position, interpolated between steps. A swap capture stops at the edge midpoint and is marked there.
  * The canonical mode replays traces and is used for every reported example. A live mode, running the network and simulator, is labelled "live, not the reported evaluation" because floating-point differences on another machine can flip near-tied argmaxes.
  * One panel shows: policy, map, k, seed and start id, step, outcome, capture time, 10-cell trails, the chosen action, base and shaping reward. Q-values are labelled "network estimate of discounted capture" for Shared and Independent DQN, and "utility (VDN, not a calibrated value)" plus Q_tot for VDN. A Q bar is an estimate, not an explanation.
* **Nothing more is built for the UI** until E1 shows the comparison is informative.

---

## 7. The first experiment (E1)

### 7.1 Gates before E1

| Gate | What | Pass condition |
|---|---|---|
| G1 simulator | C++ simulator, P1/P3/P5/P5-eta, G0-G5 with epsilon, protocol R, start-set files, exact evaluator ported or reused; produce `loops_b` P5 tables and references; measure the heuristics' validated epsilon and P5-eta feasibility | (i) Exact quantities (`stage0/rgame_b_k2.csv`, `ropt_k2.csv`, `eval_k2.csv`) match to 1e-9. (ii) Simulated rates with the new RNG layout, 20,000 episodes per cell (k=2, `loops_a` and vendored, G0-G5 x P1/P2/P3/P5, H in {50, 100, 150, 500}): where an exact value v exists, `|rate - v| <= 3 sqrt(v(1-v)/20000) + 1e-3`; elsewhere Fisher's exact test against the stage0 count, Holm-corrected, family-wise alpha 0.01. |
| G2 representation | **Labels:** the discounted-optimal ghost team against P5 on `loops_a` (maximise `E[gamma^(T-1) 1{T <= H}]`, gamma 0.99, H 100, including P5's tie randomness), by backward induction over ordered (Pac-Man, ghost 0, ghost 1, steps remaining). For each state, store the **set** of optimal joint actions (16-bit mask, tolerance 1e-9, about 300 MB, regenerable). Per-ghost targets come from one canonical optimal joint action (lowest joint index), so the two labels are consistent. **States:** those visited by the canonical policy from 50,000 protocol-R starts, split into train and held-out by start. | On held-out states, the decentralised greedy joint action lies in the optimal set in at least 0.95 of samples (mean value regret also reported), **and** executing the network gives at least 0.90 capture within H on the validation starts. Otherwise FC 64 becomes 128, then the 180k CNN, and G2 is repeated. Also reported: the discounted-optimal policy's own capture rate and RMST (the reference for the objective). |
| G3 equivalence | With k=1, the three arms with the same seed, initialisation, batch indices, masks and random draws | Q-values, targets, loss, gradients and parameters after 10 Adam steps bit-identical (or relative difference at most 1e-6 if the operation order must differ). Not judged from learning curves. |
| G4 learning signal and budget (pilot) | All three arms, 2 seeds each, 1,000,000 joint steps, learning rate 3e-4 | **Pass:** validation capture of at least 0.05 (well above random, 0.006) in at least one seed at some evaluation. Beating the heuristic is **not** a gate condition; that is H1. **Budget:** the smallest B in {300k, 600k, 1M} at which, for every arm, the mean over seeds of validation capture is at least 0.05 and differs from the mean over (B - 200k, B - 100k] by less than 2 standard errors; if none qualifies, 1M. **If no seed of any arm reaches 0.05:** outcome F is decided here, on validation data only. |
| G5 sanity | Shared VDN, k=1, `loops_a` vs P1, 2 seeds, **200,000** joint steps (100k is infeasible: epsilon only reaches 0.05 at 105k) | At least 0.95 capture at the final evaluation. **Passed** with 3-step returns and a target copy every 100 updates: 0.986 and 0.994 (`results/gate_g5/`). |

Order: G1, then G3 and G5, then G2, then G4, then the learning-rate search at the budget fixed by G4, then E1.

### 7.2 E1 specification

| Item | Value |
|---|---|
| **Primary hypothesis H1** | On `loops_a` with 2 ghosts against P5 (H = 100), **Shared VDN** reaches a higher test capture rate than the best validated scripted team, (rule, epsilon) chosen on validation |
| Secondary H2 | Shared VDN beats Shared DQN (decomposition, sharing controlled) |
| Secondary H3 | Shared DQN beats Independent DQN (sharing) |
| Setting | `loops_a`, P5 (frozen version and table hash), start-set files of 6.4; observation 3.2; rules 3.1; reward +1 / 0, gamma 0.99, H 100, unshaped |
| Arms | Shared VDN, Shared DQN, Independent DQN; 10 seeds each; budget from G4 |
| Baselines | G0-G5 with validated epsilon; untrained network; privileged references R-opt(P5), discounted optimum, R-game |
| Primary metric | test capture rate within 100 steps at each policy's validated epsilon; mean over seeds with the intervals of 6.5 |
| **Meaningful improvement (H1)** | at least +0.15 over the validated baseline, with a lower 95% bound of at least +0.05 |
| H2 / H3 | at least +0.05 with a Holm-adjusted lower bound above 0; otherwise "no detectable difference", stated with its minimum detectable difference |
| Secondary | RMST, cooperation (6.5), test conditions 2-7 (descriptive) |
| Diagnostics | finite loss (assert); captures per 1,000 training episodes; replay captures; epsilon; validation curve every 25k steps; seed SD. The **value the loss fits** stays within **[-1, 2]**: per-ghost Q for Shared and Independent DQN, `Q_tot` for VDN. Outside that range the run is stopped and **reported as a failed run, not discarded**. The true value lies in [0, 1]; the bound adds the Huber delta (1) on each side, because healthy runs overshoot to 1.2-1.7 while learning and, at k = 2, even untrained networks start below -0.1 [measured: G5 study]. The original [-0.1, 1.1] stopped runs that were still learning. Per-ghost VDN utilities are logged (min, max, slot difference) but not bounded. |

### 7.3 Resources (wall-clock on the 4-vCPU machine; component costs measured; environment stepping not measured because the simulator does not exist yet)

| Component | Estimate |
|---|---|
| G1, G3, G5 | under 1 h compute; mostly engineering |
| G2 imitation | backward induction a few minutes; training about 1-3 h per network size at 4 threads (about 6 million ghost samples per epoch, up to 20 epochs); up to about 10 h if the 180k fallback is needed |
| G4 pilot | 6 runs x 1M steps, about 1.5 h each, 4 in parallel: **about 3 h** |
| Learning-rate search | 3 arms x 3 rates x 2 seeds at the fixed budget; at 300k, about 0.47 h each, 4 in parallel: **about 2.2 h** |
| Main runs | 30 runs; at 300k: **about 3.6 h**; at 1M: **about 12 h** |
| Memory | under 1 GB per process (replay 2.8 MB, P5 table 6 MB, networks under 1 MB; LibTorch overhead dominates, assumed) |
| **Total** | **about 11-13 h wall-clock (about 45-50 core-hours)** at a 300k budget, about 30 h at 1M, excluding environment stepping, plus the engineering for the simulator, scripted policies, solver port, learner, evaluator and tests |

### 7.4 Interpreting outcomes, and the next decision

On `loops_a` against P5 the simple rule G1 (0.344) beats the coordinated rules G3-G5 (about 0.16) at epsilon = 0, so the outcomes are phrased relative to the **validated** baseline.

| Outcome | Interpretation | Next decision |
|---|---|---|
| A. RL beats the coordinated rules G3-G5 but not the validated baseline | Learning finds structure the hand-written team rules miss, but no more than a (randomised) distance chaser | Compare cycle fractions and cooperation measures; report "no meaningful improvement" for H1; inspect `loops_b` and vendored descriptively (on vendored every deterministic heuristic scores 0, so any nonzero rate beats them) |
| B. VDN beats Shared DQN | Value decomposition helps credit assignment here | Check conditions 2, 3, 6, 7 descriptively; consider QMIX only after replication on a second layout |
| C. All learned arms similar | Sharing and decomposition do not matter at this budget | Report with the minimum detectable difference; check whether all arms are near the discounted optimum (task solved) or near the baseline (learning is the bottleneck) |
| D. Heuristics match or beat RL | RL is not justified for this task as specified | Report it; do not enlarge the network unless G2 showed a capacity problem |
| E. Validation improves, held-out conditions do not | The policy is specific to layout or opponent; exploitability (condition 7) shows how | Report per condition; **E3**: train on several layouts of the family |
| F. Nothing learns (no seed reaches 0.05 on validation) | Exploration or credit assignment fails under sparse reward; the task itself is feasible (R-opt 1.0, G2 passed) | Decided at G4 on validation only, never after test results. **E1-F:** all three arms, new seeds, same budget and splits. (i) eta curriculum: P5 replaced by P1 with probability eta, annealed linearly from 0.5 to 0 over the first 50% of steps. (ii) If validation still stays below 0.05, add the shaping of 4.3 to all arms. Every change is disclosed. Not a bigger network. |

**Deliberately left for later:**
* k = 3-4 (saturated on corridor maps at H = 100; open maps and `choke_rooms` later);
* the necessity curve and cross-play;
* QMIX and independent VDN;
* multi-map training (E3);
* a learned Pac-Man;
* power pellets.

**E2 (shaping, Shared VDN only):** unshaped vs shaped (`Phi = -|S|/|V|`, lambda = 1), 10 seeds each, E1 budget and splits; diagnostics as in E1 with the de-shaped value check of 4.3. Success is measured with the base reward only. E2 is an ablation of one method, not the all-arm fallback of outcome F.

---

## 8. Questions that block implementation

1. **Primary scenario.** Do you accept that the first experiment is **two ghosts on `loops_a` against the minimax evader P5** (a privileged scripted opponent built from the exact solver), with H = 100, and that it tests "learning a better response to a fixed strong opponent", with robustness measured separately? The measurements say the original setting (vendored maze, flee script, 4 ghosts, H = 500) cannot show what learning adds.
2. **Game rules.** Do you accept that the demonstrated game follows the tile-synchronous simulator, shown in a new Qt replay view with the vendored sprites, and therefore does **not** reproduce the upstream Qt game's pixel movement, cage, power balls or sprite-overlap capture?

Not blocking, but needed before the UI stage: the operating system you will run the Qt demonstration on.

---

### Sources

Checked through search-result snippets only:
* Mnih et al., *Nature* 2015 (DQN)
* van Hasselt, Guez and Silver, AAAI 2016 (Double DQN)
* Wang et al., ICML 2016 (dueling)
* Sunehag et al., AAMAS 2018 extended abstract and arXiv:1706.05296 (VDN)
* Rashid et al., ICML 2018 (QMIX)
* Son et al., ICML 2019 (QTRAN, IGM)
* Tan, ICML 1993
* Tampuu et al., *PLoS ONE* 2017
* Gupta, Egorov and Kochenderfer, AAMAS 2017 workshops
* Christianos et al., ICML 2021
* Terry et al., arXiv:2005.13625
* Papoudakis et al., NeurIPS 2021 Datasets and Benchmarks
* Ng, Harada and Russell, ICML 1999
* Wiewiora, *JAIR* 2003
* Devlin and Kudenko, AAMAS 2011
* Grześ, AAMAS 2017
* Pardo et al., ICML 2018
* Henderson et al., AAAI 2018
* Agarwal et al., NeurIPS 2021
* Aigner and Fromme, *Discrete Applied Mathematics* 1984
* Nowakowski and Winkler, *Discrete Mathematics* 1983

Cops-and-robbers results assume alternating moves, so feasibility here was computed exactly instead of cited.
