# Project report: multi-agent DQN ghosts in a C++ Pac-Man

> **Historical document, November 2026.** This report covers the first experiment only. The scripts and folders `scripts/check_env.sh`, `env_check/` and `ui/` belonged to the development repository and are not included here. The [overview](../README.md) and the [tour of the C++ code](CPP.md) describe the finished project.

Status as of 2026-11-10: environment, simulator, learning system and the first main experiment (E1) are complete.
The next stage is generalisation to unseen maps (section 10).

This report summarises what was done and found. Details live in the documents it links:

| Document | Contents |
|---|---|
| `docs/CLOUD_ENVIRONMENT.md` | the cloud development environment |
| `docs/DESIGN.md` | the design history and learning-system v1 |
| `docs/EXPERIMENT_PLAN.md` | the reviewed experimental plan, which takes precedence over DESIGN where they differ |
| `docs/ARCHITECTURE.md` | the C++ implementation contract |
| `docs/ALGORITHMS.md` | the mathematics of everything implemented |
| `results/e1/REPORT.md` | the full statistical report of E1 |

---

## 1. Goal

A Pac-Man game in C++ where **the ghosts are reinforcement-learning agents**. Several ghosts learn to chase and capture a scripted Pac-Man, and we test whether they learn useful **cooperation**. Three multi-agent methods are compared:

* **Independent DQN:** one network per ghost.
* **Shared DQN:** one network for all ghosts, with a ghost-ID input.
* **VDN (Value Decomposition Networks):** one shared network, trained on the *sum* of the ghosts' values (a team value).

All three use Double DQN and a dueling network head.

The original repository contained a single-agent DQN prototype (`dq 2.cpp`) that trained Pac-Man. It had no `main()` and crashed during training; it is kept unchanged for reference. The project direction was changed to learning ghosts.

---

## 2. What was built, in order

| Stage | Result | Commit |
|---|---|---|
| Cloud environment | LibTorch 2.15 (CPU) and Qt 6.4 installed by the environment's setup script; `scripts/check_env.sh` verifies build, training, and checkpoint save/load/resume | `aafc06a`, `56dc5f9` |
| Qt game base | `blueskyson/Qt-pac-man` (MIT) vendored unmodified in `third_party/`, used only for maze format and sprites | `e2549aa` |
| Design and review | Learning system v1 (`DESIGN.md`); proposal numbers checked; the RL design reviewed by independent reviewers | `e13ca0e`, `860e0cf` |
| Feasibility study | Exact game solver, scripted ghost teams, six maps; showed where learning can matter (section 4) | `fe9c87c`, `4484ead` |
| Experiment plan | `EXPERIMENT_PLAN.md`, revised after a critical review (26 of 27 serious findings upheld and applied) | `df99588` |
| Implementation | C++20 simulator, minimax-evader Pac-Man, exact solver, the three learners, trainer, evaluator, 81 automated tests (89 after the later fixes) | `91275a6` |
| Sanity gate and fix | One-ghost check failed, was diagnosed (no bug), and passed after 3-step returns and faster target sync | `e8222fe` |
| Pilot and baseline | Learning confirmed against the strong evader; training budget set to 1M steps; scripted baseline frozen | `4ab4833` to `ff4fc76` |
| Main experiment E1 | 3 methods x 10 seeds, test evaluation, statistics | `8c587a9`, `2da9f7a` |

---

## 3. The game the agents play

The rules are defined by our own **tile-based simulator** (`src/sim/`), not by the vendored Qt game, which moves in pixels with timers and cannot run fast enough for training. The Qt game is only the planned visual layer.

* **Maze:** 20 x 29 grid (walls and free cells). Six maps are in `maps/`.
* **One step:** all agents see the same state and move **at the same time**.
  * Ghosts take one of 4 legal moves; walls are masked out and ghosts always move.
  * Pac-Man moves or stays.
* **Capture:** a ghost on Pac-Man's cell, or a ghost and Pac-Man **swapping** cells.
* **Episode:** ends on capture or after **H = 100** steps (a timeout is a failure).
* **Start positions:** random, with every ghost at least 8 steps from Pac-Man. Validation and test start sets are frozen in files.
* **Pac-Man is scripted** with a classical algorithm (no learning):

| Policy | Rule |
|---|---|
| **P5, minimax evader** (main opponent) | From an exact solution of the 2-ghost pursuit game, it chooses the move that keeps it alive longest against best-responding ghosts. Built per map by the exact solver (`src/exact/`). |
| P5-eta | P5 with a probability eta of a random move |
| P3 | flee: maximise the maze distance to the nearest ghost |
| P2 | flee by Manhattan distance |
| P1 | random |

* **Reward (team, shared by all ghosts):** +1 when Pac-Man is captured, 0 otherwise. Discount gamma = 0.99, so earlier captures are worth more: a capture at step t is worth 0.99^(t-1), a timeout 0.

---

## 4. Feasibility study: is the task hard enough?

Before any learning we computed, with an exact solver and scripted ghost teams (`experiments/2026-11-08_feasibility/`):

* **One ghost can never catch a fleeing Pac-Man** on any map with loops and no dead ends: 0 of 81,510 states on the original maze. Single-ghost pursuit therefore tests nothing.
* **Three or four ghosts saturate**: simple rules already capture 99-100% on corridor maps.
* **Two ghosts against the minimax evader** is the informative case.
  * On the loop map `loops_a`, the best deterministic scripted team captures at most 34%.
  * An optimal, all-knowing team captures 100% within 100 steps.
  * Success therefore requires the two ghosts to cooperate (a pincer), which one ghost alone cannot do.

This fixed the first experiment: **2 ghosts, `loops_a`, Pac-Man = minimax evader, H = 100.**

---

## 5. Learning system (see `docs/ALGORITHMS.md` for the equations)

| Component | Setting |
|---|---|
| Observation per ghost | 6 map planes (walls, Pac-Man, self, teammates by slot) and 6 context values (ghost ID, team size, time left) |
| Network | CNN 6 to 16 to 32 channels (stride 2), fully connected 1286 to 64, dueling head with the mean over legal actions; 88,213 parameters |
| Targets | Double DQN with 3-step returns; target network copied every 100 updates |
| Losses | Independent and Shared DQN: per-ghost Huber loss on the team reward. VDN: Huber loss on the sum of the ghosts' values. |
| Training | Replay 100,000 joint transitions; batch 64; 1 update per 4 steps; Adam lr 3e-4; gradient clip 10; epsilon-greedy 1.0 to 0.05 over 100k steps; 1M steps per run |
| Safety | Divergence guard (stop on non-finite values, values beyond +-10, or 1,000 consecutive updates outside [-1, 2]) |

---

## 6. Implementation and verification

C++20, about 8,300 lines in `src/`:

| Module | Contents |
|---|---|
| `src/sim/` | maze, rules, keyed random-number streams, start sets, scripted Pac-Man and ghost teams, traces |
| `src/exact/` | forced-capture table and the minimax evader, exact policy evaluation, optimal references |
| `src/rl/` | observation, network, replay, the three learners, trainer, evaluator, imitation tool |
| `src/app/` | the executables (`pm_train`, `pm_eval`, `pm_baselines`, `pm_exact`, `pm_ptable`, `pm_starts`, `pm_imitate`) |

**Verification:**
* **Automated tests:** 89 (33 simulator, 17 exact solver, 39 RL), all passing. They include:
  * capture rules;
  * determinism and bit-exact replay of recorded episodes;
  * the minimax evader matching the research implementation on 20,000 states;
  * the exact solver reproducing the feasibility numbers;
  * **the three methods being bit-identical with one ghost**.
* **Independent reviews of the RL code found no bugs.** One ran 1,488 checks of the learning maths against a separate float64 reference; the other checked 21,000 stored training steps against an independent re-simulation.
* **Reproducibility:** every run records its exact commit and source digest. Re-running a seed reproduces its training log byte for byte (checked on Shared DQN seed 0).

---

## 7. Gates before the main experiment

| Gate | Outcome |
|---|---|
| One-ghost sanity check (k=1 vs random Pac-Man) | First failed: 0.49 / 0.61 capture at 200k steps; the reward was too sparse for value to spread back. Fixed with 3-step returns and a target copy every 100 updates (tabular and network sweeps, about 31 runs). **Passed: 0.986 / 0.994.** |
| Scripted baseline, frozen on validation before any learned result | Best of 6 rules x 6 noise levels: **G3 (Voronoi team rule) with 40% random moves, 0.428**. Without noise the rules get stuck in loops against P5. |
| Pilot (all methods, 2 seeds, 1M steps) | The ghosts learn against P5 (up to 0.896). Some seeds never start learning. Budget set to 1M steps. |

---

## 8. Main experiment E1: results

Two ghosts on `loops_a` against the minimax evader. There are 10 seeds per method. Each seed's best checkpoint and evaluation noise were chosen on validation starts and then tested on 500 separate test starts.

| | Mean test capture | Seeds that learned (at least 0.2) | Mean of seeds that learned |
|---|---|---|---|
| **VDN** | **0.649** | 7 / 10 | **0.916** (0.86-0.97) |
| **Shared DQN** | 0.545 | 8 / 10 | 0.655 |
| **Independent DQN** | 0.536 | 7 / 10 | 0.748 |
| Best scripted team (G3, 40% noise) | 0.398 | — | — |
| Untrained networks | 0.003-0.006 | — | — |

**Pre-registered tests** (`results/e1/REPORT.md`):

| Hypothesis | Result |
|---|---|
| **H1: VDN beats the scripted baseline** by at least 0.15 with a lower bound of at least 0.05 | Not supported. The difference is +0.25, but its 95% interval reaches -0.02 because 3 VDN seeds never learned. |
| **H2: VDN vs Shared DQN** | No detectable difference (+0.10, p = 0.97 after Holm correction) |
| **H3: Shared DQN vs Independent DQN** | No detectable difference (+0.01) |

With the measured seed-to-seed spread, 10 seeds can only detect differences of about 0.4-0.5.

**Generalisation** (descriptive):

| Test | Learned ghosts | Scripted rules |
|---|---|---|
| Training map, new start positions | 0.54-0.65 | 0.40 |
| New layout `loops_b` | 0.03-0.06 | 0.59 |
| Dead-end map `branch_a` | about 0.01 | 0.72 |
| Simpler flee script P3 | 0.24-0.43 | 0.96-1.00 |
| Evader with 10% random moves | 0.54-0.66 | 0.93-1.00 |
| Original maze (vendored) | 0 | 0 (nobody captures P5 there in 100 steps) |

**Cooperation measures.** Learned ghosts rarely share a cell (bunching 1-5% of steps). 64-73% of captures are head-on, about the same as the scripted teams. Against P5 every capture is necessarily a pincer.

**Conclusions:**
1. **RL learned something hand-written rules could not.** VDN seeds that learned capture the strong evader 86-97% of the time, against 40% for the best scripted team.
2. **Learning is unreliable.** In every method 2-3 of 10 seeds never start learning, and this decides the statistics more than the methods' ceilings do.
3. **The skill is specialised.** Trained on one map against one nearly deterministic opponent, the ghosts learned a counter-strategy for that situation, not a general pursuit skill. They fail on new layouts and on other Pac-Man behaviours. Likely causes:
   * the walls plane never changed during training, so the network could memorise positions instead of reading the maze;
   * the evader's predictable moves could be exploited;
   * the flattened fully connected layer makes position memorisation easy.

---

## 9. Deviations from the plan, limitations and open items

**Deviations, all disclosed and applied identically to every method:**
* 3-step returns and a target copy every 100 updates (added after the sanity check).
* Divergence guard widened from [-0.1, 1.1] to [-1, 2] with a 1,000-update patience: the original rule stopped healthy runs twice.
* Sanity check judged at 200k steps (100k was infeasible with the exploration schedule).
* **No per-method learning-rate search:** 3e-4 for all, to spend compute on seeds.

**Not done yet:**
* The representation check (imitating the exact optimal policy).
* The exploitability of the learned policies.
* The shaping ablation (E2).
* Building and running the vendored Qt game (held for the repository owner's go-ahead because it is external code).
* The Qt demonstration that replays trained ghosts.

**Sources:** literature citations were checked only through search results, because the network blocks paper sites; they are marked as such in the plan.

---

## 10. Next stage: generalising to unknown maps

Planned (to be designed in detail before implementation):

1. **Many training maps.** Train on a generated family of 20 x 29 mazes, so the walls plane varies and the network must read the maze. Test only on map families never seen in training.
2. **Several opponents.** Train against a mix of Pac-Man behaviours (P5 built per map, P5-eta, P3), so the ghosts learn pursuit rather than one opponent's habits.
3. **A map-agnostic network.** Use a more convolutional architecture, with less dependence on absolute position. Compare it with the current network.
4. **Reliability.** A curriculum (easier Pac-Man first) to reduce the seeds that never learn.
5. **Evaluation** keeps the same rules: frozen held-out maps and starts, scripted baselines with tuned noise, seed-level statistics.

Open question for that stage: whether the minimax evader can be built for every generated map. The exact solver took about 0.2-14 s per map on the six 20 x 29 maps (0.2 s on `loops_a`, 2.3 s on the vendored maze, 13.5 s on the open `arena_pillars`), so it is feasible.

---

## 11. How to reproduce

```bash
scripts/check_env.sh
```

```bash
cmake -S . -B build/final -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build/final
```

```bash
cd build/final && ctest -LE slow && cd ../..
```

```bash
scripts/run_queue.sh configs/e1_jobs.txt runs/e1 4
```

```bash
python3 -I scripts/eval_e1.py --jobs 4
```

```bash
python3 -I scripts/analyze_e1.py
```

The E1 training run takes about 9-10 hours on 4 CPUs, and the evaluation about 20 minutes.
