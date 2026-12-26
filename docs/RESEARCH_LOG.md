# Research log: how we thought about the problem

> **Historical document, November 2026.** The assistant in this log is Anthropic's Claude. The `runs/` folders and the commit history that it mentions are not in this repository.

This is a dated journal of the discussion between **the author** (the student who owns this project, an
Advanced Programming project at Amirkabir University) and **the assistant** (an AI coding assistant).
It records each question or idea, who proposed it, what was done, what was measured, and what was decided.
It is written so that parts of it can be reused in the final report.

How to read it:

* Every entry has four parts: **Question / idea**, **What was done**, **Result**, **Conclusion / next**.
* A statement marked **[measured]** comes from a result file in this repository.
  A statement marked **[hypothesis]** is an explanation or expectation that has not been tested yet.
* The conversation is paraphrased, not quoted. Technical terms are explained in the glossary at the end.
* Numbers are "capture rates" unless stated otherwise: the fraction of episodes in which the ghosts catch
  Pac-Man within 100 steps. 1.00 means always, 0 means never.
* Sources: `docs/PROJECT_REPORT.md`, `docs/EXPERIMENT_PLAN.md`, `docs/DESIGN.md`, `docs/ALGORITHMS.md`,
  `results/e1/REPORT.md`, `results/gate_g4/`, `results/gate_g5/`, `results/baselines/`, `maps/e3/README.md`,
  `results/e3_baselines/SELECTED.md`, `results/e3/PROTOCOL.md`, `results/e3/DEVIATIONS.md`, `configs/e3*.cfg`,
  `runs/e3/`, `runs/e3b/` and the commit history.

Status (updated 2026-11-15): entries 1-23 are written (19-23 are not in the one-page summary table).
Entries 15-17 are pilots with one seed and one method (VDN). `runs/e3b/` holds the pilot runs; it is not stored in the repository.

---

## Summary in one page

| # | Date | Idea or question | Proposed by | Outcome |
|---|---|---|---|---|
| 1 | Nov 8 | Make the ghosts the learning agents; three multi-agent methods | author (design); comparison arms added by the assistant | adopted |
| 2 | Nov 8 | Is the task hard enough to show learning and teamwork? | author | 2 ghosts vs a strong Pac-Man is the informative case |
| 3 | Nov 9 | Why is Pac-Man scripted with minimax, which is not RL? | author (objection) | Pac-Man is the opponent, the ghosts are the RL part; author agreed |
| 4 | Nov 9 | Check the learner before the big run | assistant | first check failed, fixed, then passed |
| 5 | Nov 9 | What is the reward? (asked while E1 was training) | author (question) | +1 on capture, 0 otherwise, shared by the team; unchanged |
| 6 | Nov 9 | E1: train on one map | both | learns on that map (up to 0.97), unreliable across seeds |
| 7 | Nov 10 | Why report that the skill does not transfer? | author (question) | it is a measured finding and it defines the next step |
| 8 | Nov 10 | New training maps and borderless maps | author | 36 generated maps (half of them borderless) and borderless versions of the 6 hand-made maps built |
| 9 | Nov 10 | E3: train on 24 maps | author | no learning: random-ghost level |
| 10 | Nov 10 | Is it a bug? | assistant | no bug; rewards almost never arrive ("reward desert") |
| 11 | Nov 10 | Pilots A-D: easier opponents, shaping, distance input | assistant | all flat on unseen maps |
| 12 | Nov 10 | One map vs the same map twice vs 24 maps; 2x2 ablation | assistant | the network memorises maps, it does not learn a chasing rule |
| 13 | Nov 10 | Opponent curriculum and ghost-centred view | assistant | built; results in 15 and 16 |
| 14 | Nov 10 | Multi-part reward: catching **and seeing** Pac-Man | author | implemented in two variants; result in 17 |
| 15 | Nov 10 | Does the ghost-centred view transfer to unseen maps? | assistant | yes against the random Pac-Man: 0.53-0.59 instead of 0.10-0.19 |
| 16 | Nov 10-12 | Opponent curriculum | assistant | skill collapses if catchable opponents are removed and erodes slowly even with a gentle mix; minimax Pac-Man still not caught |
| 17 | Nov 12 | First test of the sight reward | author (idea) | variant A slightly better (0.645 vs 0.55, one seed); variant B no effect |
| 18 | Nov 12 | E3 test evaluation (pre-registered) | assistant | 0.001-0.003 for all three methods; scripted G4 0.156 |

---

## 2026-11-08 (day 1): goal, first design, and "is the task hard enough?"

### Entry 1. The goal and the first design

**Question / idea (the author).** Build a Pac-Man game in C++ in which the **ghosts** are reinforcement-learning
agents that learn to catch Pac-Man as a team. The repository already had a single-agent DQN prototype that
trained Pac-Man; it had no `main()` and crashed during training. The author also asked for a Qt version of the
game for the user interface, and suggested finding an existing open-source one.

The author brought a first design for the learning system:

* one shared CNN (a small image-style neural network) for all ghosts, with a "dueling" output head;
* Double DQN as the learning rule;
* VDN (Value Decomposition Networks) to train the ghosts toward one team goal;
* a replay memory of 100,000 joint steps;
* a team reward of +1 on capture and a small penalty of -0.001 per step.

So the author's design had one method: a shared network trained with VDN. The author had also asked earlier
whether the ghosts should use independent networks or share one.

**What was done (the assistant).**

* Prepared and verified the cloud environment (LibTorch for neural networks in C++, Qt for the interface).
* Added an MIT-licensed Qt Pac-Man (`blueskyson/Qt-pac-man`) to `third_party/`, unmodified. It is used for the
  maze format and sprites. It has not been built or run yet; that waits for the author's go-ahead because it is
  external code.
* Checked the arithmetic of the design (for example its parameter count) and wrote it down in `docs/DESIGN.md`.
* Added two comparison methods, trained with the same budget: the same shared network **without** VDN
  (**Shared DQN**) and one network per ghost (**Independent DQN**). Reason: without them, a good VDN result
  could not be credited to VDN itself.
* As part of checking the design, tested by simulation whether one ghost can catch a fleeing Pac-Man at all.
  It cannot (details in entry 2).
* Explained the three methods to the author in plain terms before any implementation, as the author requested.

**Result.** The design was internally consistent. No training had been run yet.

**Conclusion / next.** The design was adopted as "learning system v1". The author adopted the three-method
comparison: **Independent DQN** (one network per ghost), **Shared DQN** (one network for all ghosts) and **VDN**
(one shared network trained on the sum of the ghosts' values). Later reviews changed some details (see entries
4 and 5).

### Entry 2. Is the task hard enough to show anything?

**How the question came up.** The design check of entry 1 had already shown **[measured]** that one ghost never
catches a fleeing Pac-Man on the original maze (0 of 81,510 starts). The author asked whether this meant "RL did
not work". The assistant clarified that no learning had been run yet. The 0% is a property of the maze, not a
failure of learning: Pac-Man is as fast as a ghost and can circle a loop forever.

**Question / idea (the author).** After that, and before implementing, the author asked for a critical review of
the task's difficulty. The concern: on a simple maze, or against a weak Pac-Man, even one ghost with a simple rule
might win. With four ghosts, capture could be easy just because more routes are covered. A high capture rate
would then say little about learning or cooperation. The author also stated that "a simpler method is enough"
would be a useful finding too.

**What was done (the assistant).** A full feasibility study without any learning: an exact game solver and
several hand-written ("scripted") ghost teams, on six maps.

**Result [measured]** (`docs/PROJECT_REPORT.md`, section 4):

* **One ghost can never catch a fleeing Pac-Man** on a map with loops and no dead ends (the 0 of 81,510 above).
* **Three or four ghosts are too easy:** simple rules already capture 99-100% on corridor maps.
* **Two ghosts against a strong Pac-Man is the informative case.** On the map `loops_a`, the best deterministic
  scripted team captures at most 34%, while a perfect team captures 100% within 100 steps.

**Conclusion / next.** The first experiment was fixed: **2 ghosts, map `loops_a`, a strong scripted Pac-Man,
100 steps per episode.** Success there requires the two ghosts to cooperate (a pincer), which is what the
project wants to show.

---

## 2026-11-09 (day 2): the opponent, the checks, the reward, and experiment E1

### Entry 3. Why is Pac-Man controlled by minimax, which is not RL?

**Question / idea (the author, an objection).** The plan said Pac-Man would use a "minimax evader". The author
objected: minimax is not a reinforcement-learning algorithm, so it would not showcase the project's work.

**Discussion.** The assistant explained the roles:

| Character | Controlled by | Does it learn? |
|---|---|---|
| Ghosts (2) | the three RL methods | yes; this is the showcase |
| Pac-Man | a fixed classical algorithm | no; it is the opponent |

The minimax evader is only a very good escaper. At every step it picks the move that keeps Pac-Man alive
longest, assuming the ghosts chase well. It plays the part of a strong sparring partner. The reason to want a
strong one **[measured in the feasibility study]**: against a simple fleeing Pac-Man, two ghosts that just walk
the shortest path already catch him most of the time, so a trained team with a similar score would prove little.
Against the strong evader those simple rules mostly fail, yet capture is still possible with cooperation.

**Result.** The author agreed: Pac-Man uses a classical evasion algorithm and the ghosts learn. The author also
said that if a better algorithm exists for Pac-Man's escape, it may be used.

**Conclusion / next.** The minimax evader (called **P5** in the code) stays as the main opponent. A truly
optimal evader would randomise its moves, but computing it was judged impractical. A noisy variant (P5 with a
chance of a random move, "P5-eta") and simpler flee scripts (P3, P2) and a random Pac-Man (P1) were added as test
opponents. Implementation started: a fast tile-based simulator, the evader, an exact solver and the three
learners, with automated tests (one of them checks that the three methods are bit-identical with one ghost).

### Entry 4. Checks ("gates") before the main experiment

**Question / idea (the assistant).** Do not start a 10-hour experiment before cheap checks pass.

**What was done and result [measured]** (`docs/PROJECT_REPORT.md`, section 7):

| Check | Outcome |
|---|---|
| One ghost vs a random Pac-Man (an easy task the learner must solve) | **Failed first:** 0.49 / 0.61 capture at 200k steps (two seeds). Code reviews found no bug. The reward was too sparse for the value to spread back through the steps. Fixed with **3-step returns** and copying the target network **every 100 updates**. **Passed:** 0.986 / 0.994. |
| Scripted baseline, frozen before any learned result | Best hand-written team on validation: rule "G3" with 40% random moves, **0.428**. |
| Pilot: all three methods, 2 seeds, 1M steps | The ghosts do learn against P5 (best run 0.896). Some seeds never start learning. Training length set to 1M steps. |

A safety rule that stops a run when its values "blow up" (the divergence guard) stopped healthy runs twice
**[measured]**: once in the one-ghost study (runs that were still learning) and once in the pilot (VDN seed 0,
stopped at 963,040 steps while its validation capture was 0.896). The guard was relaxed in two steps. First
its bounds were widened from [-0.1, 1.1] to [-1, 2]. Then, after the pilot case, a stop was made to need 1,000
bad updates in a row or one extreme value (beyond +-10).

**Conclusion / next.** All changes were applied identically to the three methods and are listed as deviations
from the plan. The main experiment E1 could start.

### Entry 5. What reward do the ghosts get?

**Question / idea (the author).** The author asked how the reward for the pursuing ghosts is defined.

Timing: the reward had been fixed in the experiment plan on days 1-2. The author asked about it on the evening
of Nov 9, while E1 (entry 6) was already training with it (24 of 30 runs were done).

**Answer (the assistant).** One **team reward**, the same for both ghosts:

* **+1** on the step where Pac-Man is captured;
* **0** on every other step, including a timeout.

Future rewards are discounted by 0.99 per step, so an early capture is worth more than a late one and any capture
is worth more than none. This discount replaces the -0.001 step penalty of the first design, which was found to
add very little and was dropped.

Why **shared**: the ghost that blocks the escape route gets the same reward as the ghost that makes the catch, so
the goal is pure teamwork.

Why **sparse** (no bonus for "getting closer"): a hand-made hint would mix our own rule into the result, and
"walk toward Pac-Man" is exactly the behaviour that fails against the strong evader.

The cost of a sparse reward was stated openly: random ghosts rarely catch the evader, so the learning signal is
rare. This is why 3-step returns had been added (entry 4). A "shaped" reward (an extra hint that provably does
not change the best strategy) was listed as a planned later experiment.

**Conclusion / next.** The reward stayed as it was; E1 was already running with it. This entry matters later:
the reward question comes back in entries 10, 11 and 14.

### Entry 6. Experiment E1: one map

**Question.** On `loops_a` against the minimax evader, do the learned ghosts beat the best scripted team, and do
the three methods differ?

**What was done.** 3 methods x 10 seeds, 1M steps each. Each run's best checkpoint was chosen on validation
starts and then tested on 500 separate test starts. The hypotheses and tests were written down before the
results existed ("pre-registered").

**Result [measured]** (`results/e1/REPORT.md`):

| | Mean test capture | Seeds that learned | Mean of the seeds that learned |
|---|---|---|---|
| VDN | 0.649 | 7 of 10 | 0.916 (range 0.86-0.97) |
| Shared DQN | 0.545 | 8 of 10 | 0.655 |
| Independent DQN | 0.536 | 7 of 10 | 0.748 |
| Best scripted team (G3, 40% noise) | 0.398 | - | - |
| Untrained networks | 0.003-0.006 | - | - |

Statistics:

* **H1** (VDN beats the scripted baseline by a clear margin): **not supported.** The difference is +0.251, but
  the 95% interval is [-0.023, +0.493], because 3 of 10 VDN seeds never learned.
* **H2** (VDN vs Shared DQN) and **H3** (Shared vs Independent): **no detectable difference.** With this much
  seed-to-seed spread, 10 seeds can only detect differences of about 0.4-0.5.

Transfer to situations not seen in training:

| Test | Learned ghosts | Scripted rules |
|---|---|---|
| Training map, new start positions | 0.54-0.65 | 0.40 |
| New layout `loops_b` | 0.03-0.06 | 0.59 |
| Dead-end map `branch_a` | about 0.01 | 0.72 |
| Simpler fleeing Pac-Man (P3) on the training map | 0.24-0.43 | 0.96-1.00 |
| Evader with 10% random moves | 0.54-0.66 | 0.93-1.00 |

**Conclusion.**

1. RL learned something the hand-written rules could not: VDN seeds that learned capture the strong evader
   86-97% of the time, against 40% for the best scripted team.
2. Learning is unreliable: in every method 2-3 of 10 seeds never start.
3. The skill is specialised to one map and one opponent.

---

## 2026-11-10 (day 3): generalising to unknown maps

### Entry 7. Why is "it does not transfer" a reportable finding?

**Question / idea (the author).** The assistant had written that the skill does not transfer to new maps or other
Pac-Man behaviours, and that these are legitimate findings to report. The author asked why it said this.

**Answer (the assistant).** The statement rests on the transfer table in entry 6. On the training map the learned
ghosts beat the rules; as soon as the map or the opponent changes, they fall far below even simple rules.

Likely causes **[hypotheses at that time]**:

* only one map in training, so the "walls" part of the input never changed and the network never had to learn
  what walls mean; it could memorise "at this position, go this way";
* only one, nearly deterministic opponent, whose habits can be exploited;
* the network's last layers read the board position by position, which makes memorising easy.

What it does **not** mean: that RL cannot generalise. Only this setup (one map, one opponent) did not.

Why it is useful: it says exactly *what* was learned (a strong counter-strategy, not a general hunting skill),
it is measured, and it gives a clear next experiment.

**Conclusion / next (the author).** Document everything so far (`docs/PROJECT_REPORT.md` was written), then try to
generalise to unknown maps.

### Entry 8. New training maps and borderless maps

**Question / idea (the author).** Create new maps for training, create some borderless maps, and run the three
algorithms on them.

**What was done (the assistant)** (`maps/e3/README.md`):

* **Three map families**, all 20 x 29: `maze` (corridors), `rooms` (rooms joined by doors) and `open` (open arenas
  with obstacles). Each comes **bordered** (solid outer wall) and **borderless**.
* **Borderless ("wrap") rule:** a free cell on an edge connects to the cell on the opposite edge when that cell
  is also free. Walking off one side re-enters on the other, like the tunnel in classic Pac-Man.
* **Splits:** 24 maps for training (4 per family and border type), 6 for validation, 6 held out for testing.
  39 candidates were generated; 3 failed a feasibility filter and were replaced.
* **More test maps:** the six hand-made maps, plus a borderless version of each. So there are 18 test maps that
  are never trained on.
* **Feasibility filter:** a map is kept only if two perfect ghosts can force a capture from (nearly) every start.
  One borderless map (`vendored_wrap`) fails this and is kept for description only.
* **Opponents in training:** a mix of the minimax evader (50%), the noisy minimax evader (25%) and the
  flee script P3 (25%). Each episode picks a random map and a random opponent.
* **Scripted baseline**, chosen on the validation maps only: rule "G4" without noise, mean capture **0.0925**.
  (Hand-written rules are weak against the minimax evader on these maps too.)
* **Pre-registered protocol** (`results/e3/PROTOCOL.md`): how checkpoints are chosen, which tests are run and how
  results are judged were fixed in writing before any full test result existed.

**Conclusion / next.** Launch E3: 3 methods x 4 seeds, 2M steps, same learner and same reward as E1.

### Entry 9. Experiment E3: training on 24 maps

**Question.** With many maps and several opponents, do the ghosts learn a pursuit skill that works on maps they
have never seen?

**Result [measured]** (`runs/e3/*/val.csv`, `runs/e3/*/train_log.csv`, `results/e3/DEVIATIONS.md`):

* All six finished runs (3 methods x 2 seeds, 2M steps each) ended at the level of **randomly moving ghosts**.
* Captures during training: between 1 and 23 per 1,000 episodes from 150k steps on, with no upward trend.
* Validation on the 6 unseen maps against the minimax evader: 0 in every run at the end, except one run with
  0.0008 (one capture in 1,200 episodes).
* The networks' value estimates collapsed to about 0.007 (in E1 they were about 0.35).

**Deviation from the plan (the assistant; recorded in `results/e3/DEVIATIONS.md`).** After the first four runs
were clearly flat, the remaining seeds (2 and 3) were not launched. This "futility stop" freed the computer for
diagnosis. E3 therefore has 2 seeds per method instead of 4. The skipped runs can be reproduced exactly later.

**Conclusion / next.** E3 did not learn. Before changing anything, find out whether this is a bug.
The held-out test evaluation of the six runs is still running at the time of writing; given the validation
numbers, values near zero are expected **[expectation, not yet measured]**.

### Entry 10. Diagnosis: bug, or a real learning problem?

**Question / idea (the assistant).** Is the multi-map code wrong, or is the task too hard for this learner?

**What was done and result [measured]** (`results/e3/DEVIATIONS.md`):

* **No bug found.** Three independent code audits found none.
* Given only `loops_a`, the new multi-map trainer **reproduces an E1 run byte for byte**.
* **240,000** stored training samples from a real 24-map run (including 8,604 wrap-around moves) were recomputed
  independently with **zero mismatches**.
* **Reward desert.** On the 24 training maps, randomly moving ghosts caught the minimax evader in
  **0 of 2,400** episodes. They caught P3 0.4-0.5% of the time and the noisy evader 3.1%. With the E3 opponent
  mix this gives about 9 captures per 1,000 episodes, the rate seen in the logs. About 90% of those captures come
  from the noisy evader's own random moves, not from anything the ghosts did.
* For comparison, on `loops_a` in E1 random ghosts caught the evader about 1% of the time. That was enough for
  learning to start; on the new maps nothing starts it.

**Conclusion.** The failure is real, not a coding error. First explanation **[hypothesis]**: the ghosts almost
never see a reward they caused, so there is nothing to learn from. The next entries test this.

### Entry 11. Pilots A-D: easier opponents, reward shaping, distance input

**Question / idea (the assistant).** If the missing reward is the cause, giving more reward or a denser reward
should fix it. Four short pilots (VDN, one seed, 500k steps, the same 24 maps) each change one or two things:

| Pilot | Change from E3 | What it tests |
|---|---|---|
| A | easier opponents: random Pac-Man 50%, noisy evader 50% | is reward frequency the problem? |
| B | **reward shaping**: a small extra reward for reducing the shortest-path distance to Pac-Man | is reward density the problem? |
| C | **distance plane**: an extra input that gives, for every cell, the shortest-path distance to Pac-Man | can the network not work out where Pac-Man is by path? |
| D | distance plane + shaping | both together |

Pilots B, C and D kept the original hard opponent mix of E3; only pilot A used easier opponents. The validation
columns below show all three opponents for every pilot.

The shaping used here is "potential-based". This form is known not to change which strategy is best; it only
changes how quickly the learner gets feedback. Logged captures and validation always count real captures only.
Both new features are off by default, and with them off the results are byte-identical to the old code.

**Result [measured]** (`runs/e3b/*/val.csv`; mean over the 6 unseen validation maps, ten checkpoints per run):

| Pilot | vs random Pac-Man | vs noisy minimax | vs minimax | Training captures per 1,000 episodes |
|---|---|---|---|---|
| A (easier opponents) | 0.12-0.15 | 0.01-0.03 | 0 | about 95-125, flat |
| B (shaping) | 0.15-0.21 | 0.02-0.04 | 0 | about 11, flat |
| C (distance plane) | 0.10-0.15 | 0.01-0.03 | 0 (one capture) | about 6-18, flat |
| D (distance plane + shaping) | 0.09-0.16 | 0.01-0.02 | 0 | about 4-12, flat |

The last column (`runs/e3b/*/train_log.csv`, from 150k steps on) is not comparable between A and the others,
because A trains against easier opponents. B, C and D are at the same level as plain E3 (1-23).

No pilot shows an upward trend. In pilot A the capture rate was the same when the ghosts moved almost randomly
(start of training) and when they followed their network (end of training).

For reference, on a validation map against the random Pac-Man a scripted "walk the shortest path" ghost team
catches 100%, according to the assistant's check during the session.

**Conclusion.** More reward (A) and denser reward (B) are **not enough**, and neither is giving the distance as
an input (C, D). The "reward desert" is real but it is not the whole story.

### Entry 12. One map, the same map twice, 24 maps; and the 2x2 ablation

**Question / idea (the assistant).** Separate three possibilities: (1) the multi-map code path is broken,
(2) the learning setup itself is broken, (3) the learner works but cannot handle many layouts.

**What was done.** Three short runs (150k steps) with the distance plane and shaping, against the random Pac-Man:
one generated map; the same map listed twice (this forces the multi-map code on identical data); all 24 maps.
Then a **2x2 ablation** on the 24 maps against the random Pac-Man (400k steps): distance plane yes/no x shaping
yes/no (`configs/e3b_abl_*.cfg`).

**Result.**

* **One map:** captures rose from 27% to **98%** in 150k steps. *(Reported by the assistant during the session;
  these three short runs are not stored in the repository.)*
* **Same map twice:** identical to the one-map run. So the multi-map code is not the problem.
* **Ablation [measured]** (`runs/e3b/abl_*`): all four variants improve **on their training maps**. Training
  captures per 1,000 episodes at the end: plain 233, distance only 295, shaping only 303, both 343 (random
  ghosts: about 110). But validation on the 6 unseen maps stayed between 0.11 and 0.21 in all four runs, with
  no trend.
* **Seen vs unseen maps**, best variant, final model (`docs/ALGORITHMS.md`):

  | Ghosts / maps | Capture vs random Pac-Man |
  |---|---|
  | Trained ghosts, training maps | 0.13-0.31 |
  | Trained ghosts, unseen maps | 0.10-0.16 |
  | Scripted shortest-path chaser, unseen maps | 1.00 |

An honest note on the process: after the one-map result, the assistant first reported that the ghosts "can now
learn to generalise". The ablation, one hour later, showed that this was too optimistic. The improvement was on
the training maps only.

**Conclusion.** The ghosts **memorise individual maps**; they do not learn a chasing rule that carries over.
Explanation **[hypothesis, consistent with all measurements so far]**: the network shrinks the board and then a
fully connected layer reads each board position separately. A simple local rule such as "step to the neighbour
cell that is closer to Pac-Man" has to be learned again for every position on every map. That is possible on one
map and does not transfer to a new one. So the main bottleneck appears to be the **network design
(generalisation)**, more than the reward or the inputs.

### Entry 13. Two remedies built: opponent curriculum and ghost-centred view

**Question / idea (the assistant).**

* **Opponent curriculum.** Start training against an easy Pac-Man (random), then switch to harder ones at fixed
  step counts. Reason: against perfect evaders the distance hardly shrinks whatever the ghosts do, so early
  learning has no signal. Setting: `opponent_schedule`.
* **Ghost-centred ("egocentric") view.** Shift every input plane so that the ghost itself is always at the
  centre cell. Nothing is lost (the shift wraps around), and the ghost's neighbourhood always lands on the same
  inputs, wherever the ghost is on the board. The local chasing rule then needs to be learned only once.
  Setting: `obs_egocentric`.

**What was done.** Both were implemented as optional settings, with tests and an independent review. With the
settings off, results are byte-identical to the previous code.

**Result.** Code only at this point. Each feature passed its tests on its own, and the merged code with both
features was rebuilt and passed the learning-code tests. The training results are in entries 15 and 16.

**Conclusion / next.** A pilot with the ghost-centred view (entry 15), then the curriculum (entry 16).

### Entry 14. The author's proposal: a reward with several parts, including "seeing Pac-Man"

**Question / idea (the author).** Two connected points.

1. **A hypothesis about why the multi-map training fails.** On random or unknown maps the agent does not learn
   the map, so the problem it has to solve is much harder and more "non-linear" than on one known, bounded map.
   A known map removes much of that difficulty.
2. **A proposal to upgrade the reward.** Use a reward with several components instead of one:
   * a reward for **catching** Pac-Man (as now), and
   * a reward for **seeing** Pac-Man.

   The expectation: in a multi-agent setting, when one ghost sees Pac-Man it will in the end learn to inform the
   other ghosts, and this will help the algorithm work.

   The author recalls raising this idea the previous day. The written record of that day contains the question
   about how the reward is defined (entry 5); the multi-part proposal appears for the first time on Nov 10.

**Discussion points (the assistant's assessment, recorded as discussion, not as results).**

* **(a) The idea is being implemented in two variants so they can be compared.**
  * *Variant A, potential-based:* the team gains a reward when a ghost gets line of sight to Pac-Man and loses
    it again when sight is lost. Like the distance shaping in entry 11, this form provably keeps the same best
    strategy.
  * *Variant B, plain bonus (the author's idea taken literally):* a small reward on every step in which a ghost
    sees Pac-Man. The risk is "farming": the ghosts may learn to keep Pac-Man in view and follow him without
    catching him, because that keeps paying. The experiment will show whether this happens.

  The assistant's definition of "seeing" (line of sight): same row or same column with no wall in between,
  including through a wrap-around edge on borderless maps.
* **(b) About "informing the other ghosts".** At present every ghost already observes the whole board, so each
  one always knows where Pac-Man is. There is also no channel through which ghosts could send messages. So a
  ghost that sees Pac-Man has nothing new to tell the others, and "informing" cannot emerge in the current game.
  For the author's idea to apply fully, the game would have to be made **partially observable**: the ghosts
  would know Pac-Man's position only while some ghost has line of sight. This is a possible future extension; it
  has not been started.
* **(c) Where the bottleneck seems to be.** The author's first point agrees with the measurements: unknown maps
  are much harder, and the network memorises a map instead of learning a general rule (entry 12). But the pilots
  so far suggest that the limiting factor is the network's ability to generalise, rather than the reward: a
  reward for getting closer to Pac-Man did not help on unseen maps (entries 11 and 12). For this reason the
  sight reward will be tested **together with the ghost-centred view** of entry 13, which targets the
  generalisation problem directly.

**What was done.** The sight reward was implemented in both variants (optional, off by default; settings
`sight_coef` for variant A and `sight_bonus` for variant B), with 11 tests and an independent review that found
five minor issues, all fixed. With both settings off, results are byte-identical to the previous code.

**Result.** See entry 17 for the first training runs with it.

**Conclusion / next.** Pilot with the ghost-centred view plus the sight reward on the 24 maps (entry 17).

### Entry 15. First test of the ghost-centred view: the ghosts work on unseen maps

**Question (the assistant).** Does the ghost-centred view of entry 13 give transfer to maps the ghosts never
trained on?

**What was done.** Two pilots on the 24 training maps against the random Pac-Man, 400,000 steps, VDN, one seed:
the ghost-centred view alone, and the ghost-centred view with the distance input and distance shaping.

**Result [measured].** Capture rate on the 6 unseen validation maps (100 starts per map):

| Setup | Unseen maps |
|---|---|
| Earlier pilots, no ghost-centred view (entries 11-12) | 0.10-0.19 (the level of random ghosts) |
| Ghost-centred view alone | 0.53-0.59 |
| Ghost-centred view + distance input + shaping | 0.48-0.56 |

Per unseen map at the end of the run (ghost-centred alone / with distance input and shaping):
maze bordered 0.33 / 0.24; maze borderless 0.30 / 0.27; rooms bordered 0.35 / 0.52; rooms borderless
0.86 / 0.76; open bordered 0.88 / 0.71; open borderless 0.60 / 0.56.

The jump came within the first 100,000 steps and then levelled off. Mazes are the hardest family. The distance
input and the distance shaping added nothing against the random Pac-Man.

**Conclusion.** This is the first time the ghosts catch Pac-Man on maps they never saw. It supports the
hypothesis of entry 12: the old network had to relearn the chasing rule at every board position. It is one seed
against the easiest opponent, so it shows the transfer problem can be fixed; it does not show the task is solved.

### Entry 16. Opponent curriculum: the skill is learned, then lost when the hard evaders take over

**Question (the assistant).** Does the skill survive when the opponents change from the random Pac-Man to the
evaders that flee well?

**What was done.** Curriculum pilots with the ghost-centred view, 1,000,000 steps, VDN, one seed. All start with
the random Pac-Man, switch at 200,000 steps to half random and half noisy minimax (10% random moves), and switch
again at 500,000 steps to a final mix. Validation is on the 6 unseen maps against three opponents.

*First attempt:* the final mix is the original E3 mix (half minimax, a quarter noisy minimax, a quarter
BFS-flee; no random Pac-Man). Run with and without the distance input and shaping.

**Result [measured], first attempt (ghost-centred view alone).**

| Stage | vs random Pac-Man | vs noisy minimax | vs minimax |
|---|---|---|---|
| Up to 500,000 steps | 0.53-0.62 | 0.38-0.58 | about 0 |
| End of the run (after the E3 mix took over) | 0.17 | 0.03 | 0 |

Training captures fell from about 670 per 1,000 episodes to about 10-20. The variant with the distance input
and shaping was worse before the switch (0.14-0.33 against the noisy minimax) and collapsed the same way.

**Reading of the result [hypothesis].** When almost no episode ends in a capture, the learning targets are
almost all zero and the learned values drain back to zero. The ghosts forget how to chase.

*Second attempt:* the final mix keeps opponents that can be caught. Mix 1: a quarter each of random, noisy
minimax, minimax and BFS-flee. Mix 2: 20% random, 30% very noisy minimax (30% random moves), 30% noisy minimax,
10% minimax, 10% BFS-flee.

**Result [measured], second attempt (both runs finished).**

| | vs random Pac-Man | vs noisy minimax | vs minimax | training captures per 1,000 |
|---|---|---|---|---|
| Both mixes at 500,000 steps (before the final stage) | 0.62 | 0.58 | 0.003 | about 670 |
| Mix 1 (a quarter each), at 800,000 | 0.50 | 0.28 | 0.000 | about 260 |
| Mix 1, end of run (1,000,000) | 0.32 | 0.08 | 0.000 | about 210 |
| Mix 2 (gentle), at 800,000 | 0.58 | 0.44 | 0.005 | about 550 |
| Mix 2, end of run (1,000,000) | 0.50 | 0.32 | 0.000 | about 510 |

**Conclusion.** Keeping catchable opponents in the mix avoids the sudden collapse, but it does not stop the
loss: the skill **erodes slowly**, faster the more uncatchable opponents are in the mix. With a quarter each,
most of the skill against the noisy minimax is gone by the end; with the gentle mix it has fallen from 0.58 to
0.32 and is still falling. And **the pure minimax Pac-Man is essentially never caught** on the unseen maps, at
any stage of any curriculum. The ghosts learn to chase; they have not learned the coordinated cornering that a
perfect evader requires, and episodes they cannot win pull the learned values down.

### Entry 17. First test of the author's sight reward

**Question (the author's proposal, entry 14).** Does a reward for seeing Pac-Man help?

**What was done.** Two pilots identical to the "ghost-centred view alone" pilot of entry 15 (24 maps, random
Pac-Man, 400,000 steps, VDN, one seed), plus the sight reward: variant A with coefficient 0.5, and variant B
with a bonus of 0.01 per step.

**Result [measured].** Capture rate on the 6 unseen maps:

| Setup | Last 200,000 steps | End of run |
|---|---|---|
| No sight reward (entry 15) | 0.53-0.57 | 0.55 |
| Variant A (reward on gaining sight) | 0.59-0.65 | 0.645 |
| Variant B (per-step bonus) | 0.51-0.58 | 0.55 |

Per unseen map at the end, variant A: maze bordered 0.31, maze borderless 0.37, rooms bordered 0.55, rooms
borderless 0.98, open bordered 0.89, open borderless 0.77.

**Conclusion.**

* Variant A ended about 0.05-0.09 above the run without a sight reward and was still rising. This is
  **suggestive, not established**: one seed each, and each validation value has an uncertainty of about 0.02.
* Variant B made no visible difference. At this small bonus there is no sign of "farming" (training captures
  were as high as without it).
* Still to test: more seeds, the three methods, and harder opponents. The author's "inform the others" idea
  itself still needs the partially observable game of entry 14, point (b).

### Entry 18. The E3 test evaluation (the pre-registered result)

**What was done.** The six E3 runs of entry 9 were evaluated on the held-out test maps with the protocol fixed
in advance (`results/e3/PROTOCOL.md`), together with untrained networks and the scripted team G4.

**Result [measured].** Mean capture rate over the 17 held-out maps on which capture can be forced, against the
minimax Pac-Man:

| Team | Capture rate |
|---|---|
| VDN (2 seeds) | 0.003 |
| Shared DQN (2 seeds) | 0.001 |
| Independent DQN (2 seeds) | 0.002 |
| Untrained networks | 0.000-0.002 |
| Scripted team G4 | 0.156 |

None of the six runs counts as "learned" under the rule fixed in advance. Full tables:
`results/e3/REPORT_STATS.md`; deviations (2 seeds per method instead of 4): `results/e3/DEVIATIONS.md`.

**Conclusion.** The original E3 setup fails completely on held-out maps, as the validation numbers predicted.
It is the negative baseline against which the new setups (entries 15-17) will be compared.

---

### Entry 19. Is capture guaranteed when the ghosts cannot see Pac-Man's move? (oracle for an imitation test)

**Why.** Entry 18 left one question open: do the ghosts fail against P5 on unseen maps because the network
cannot represent or generalise the right decisions, or because RL does not find them? To separate the two,
the next experiment teaches the network the optimal decisions directly (supervised imitation). That needs a
correct definition of "optimal" first.

**What was wrong with the existing reference.** The P5 table gives the capture time when Pac-Man moves first
and the ghosts see his move. The real game is simultaneous. So a new table was computed for the simultaneous
game: the number of steps within which the two ghosts can *guarantee* capture, in two versions: against any
evader (T_all), and against P5 only (T_p5; P5 breaks ties at random, so the ghosts must cover every move P5
might make).

**Measured (exact, all 48 maps; `results/imit/ORACLE.md`).**

| | training maps (24) | validation maps (6) | test maps (18) |
|---|---|---|---|
| Starts with guaranteed capture against **any** evader (mean over maps) | 0.56 | 0.59 | 0.58 |
| Maps where that holds for at least 99% of starts (within 90 steps) | 8 | 2 | 9 |
| Starts with guaranteed capture against **P5** (mean over maps) | 1.00 | 1.00 | 0.89 |
| Maps where that holds for at least 99% of starts (within 90 steps) | 24 | 6 | 15 |
| Extra steps of the P5 guarantee over the old table (mean) | 1.7 | 1.7 | 4.6 |

* Against **P5**, capture is guaranteed from every start on every training and validation map, within at most
  85 steps. The old table was only slightly optimistic there (0.04-0.6 steps on maze maps, 1.2-3.7 on rooms
  and open maps).
* Against **an arbitrary evader**, capture is guaranteed everywhere only on the maze maps. On rooms and open
  maps it is guaranteed from about half of the starts or almost none. What this does and does not show:
  there, no fixed (deterministic) ghost plan has a guaranteed capture time against a worst-case evader, one
  that always happens to pick the reply that is worst for the ghosts' actual move. It does not show that a
  real evader, who cannot see the ghosts' move either, escapes: whether ghosts that randomise still capture
  with probability 1 was not measured.
* Three test maps fall outside the P5 guarantee for most starts, in two different ways. On `arena_pillars`
  capture against P5 is guaranteed from every start, but only 52% of the starts are within 90 steps (the
  longest needs 142, more than the 100-step episode). On `arena_pillars_wrap` and `vendored_wrap` there is no
  guarantee at all from about 98% of the starts (guaranteed from 1.6% and 1.2%). The old table called
  `arena_pillars_wrap` fully forced.
  "No guarantee" does not mean "no capture": P5 picks among its tied moves at random, so the ghosts can
  still win by chance. What capture rate is achievable there is not known; the old "fully forced" label
  overstates it.

**Decision (rule fixed before any learning result).** Labels for the imitation experiment are the optimal
joint actions against P5 (T_p5), because T_all fails the pre-registered rule. Protocol, run matrix, thresholds
and the reading of the outcomes: `results/imit/PROTOCOL.md`. At the time of this entry the experiment had not been run; the result is entry 20.

**Protocol revised after a code review, still before the experiment.** A check on 3 training maps showed two
things that would have distorted the reading, so the protocol was changed first (its section 10): the network
of the last training epoch, not the one picked by the validation maps, is used to judge the training maps
(the picked one was an early epoch that caught P5 in 12-21% of episodes where the last caught 46-59%); and
"chooses an optimal action in 96-98% of the labelled states" did not mean "catches P5": in its own episodes
the same network chose optimally only 70-74% of the time. The report now measures that directly.

### Entry 20. Supervised imitation of the optimal ghosts: the result

**Question (the author's).** Before changing the RL method again: can the network, with the existing
encoder, learn the optimal ghost behaviour at all if it is simply shown the optimal actions? Two heads were
compared (one action per ghost, as in Shared/VDN; one centralized choice among the 16 joint actions), three
inputs (plain, ghost-centred, ghost-centred + distance plane), two seeds each: 12 runs, 40 epochs, 384,000
labelled states from the 24 training maps. The loss accepts every optimal joint action. Protocol fixed in
advance: `results/imit/PROTOCOL.md`; full tables: `results/imit/REPORT.md`.

**Result on the training maps [measured].** Final epoch, mean of two seeds. "Valid" = the chosen joint action
is one of the optimal ones.

| head / input | valid, trained states | valid, held-out states | valid in its own episodes | catch rate vs P5 |
|---|---|---|---|---|
| per-ghost, plain | 0.91-0.94 | 0.862 | 0.662 | 0.268 |
| per-ghost, ghost-centred | 0.89-0.93 | 0.851 | 0.681 | 0.272 |
| per-ghost, ghost-centred + distance | 0.93-0.96 | 0.887 | 0.709 | 0.357 |
| centralized, plain | 0.92-0.95 | 0.867 | 0.683 | 0.356 |
| centralized, ghost-centred | 0.91-0.93 | 0.860 | 0.693 | 0.364 |
| centralized, ghost-centred + distance | 0.92-0.94 | 0.889 | 0.715 | 0.360 |
| oracle | 1 | 1 | 1 | 1.000 |
| scripted G4 | - | - | 0.682 | 0.133 |
| best RL pilot (entry 17, sight variant A) | - | - | 0.517 | 0.018 |

The thresholds fixed in advance were 0.95 (valid) and 0.90 (catch). No configuration reaches either.

**Result on unseen maps [measured].** Test maps (15 headline maps, evaluated once), network picked on the
validation maps:

| head / input | valid, test states | catch rate vs P5, test |
|---|---|---|
| per-ghost, plain | 0.478 | 0.010 |
| per-ghost, ghost-centred | 0.598 | 0.060 |
| per-ghost, ghost-centred + distance | 0.662 | 0.076 |
| centralized, plain | 0.512 | 0.022 |
| centralized, ghost-centred | 0.603 | 0.083 |
| centralized, ghost-centred + distance | 0.655 | 0.118 |
| oracle | 1 | 1.000 |
| scripted G4 | - | 0.176 |
| best RL pilot | - | 0.010 |

An untrained network is "valid" in about 0.4 of states, because several joint actions are usually optimal.

**What this shows.**
- [measured] The outcome is the first branch of the decision tree written before the run: near-oracle
  behaviour is not reached even on the training maps. The network does not even fit the states it was
  trained on completely (about 0.93 after 40 epochs, loss still clearly above zero).
- [measured] A small error rate per step is fatal against P5. Networks that are right in about 0.87 of
  held-out states are right in only about 0.70 of the states of their own episodes, and catch P5 in about a
  third of them. G4 shows the same: 0.68 valid moves, 0.13 catches. Against the random Pac-Man the same
  networks catch 0.93-0.99 on training maps.
- [measured] Imitation is still far ahead of RL on the training maps (0.27-0.36 against P5, RL pilot 0.02).
- [measured] The per-ghost head is not the bottleneck: both heads end at the same level with the best input.
- [measured] New maps: the valid rate drops to 0.48-0.66 and the best validation score is reached in epoch
  1-4 for ten of the twelve runs; afterwards the network improves on its own maps and gets worse on new ones.
  The ghost-centred view and the distance plane each help (0.48 -> 0.60 -> 0.66), as they did in RL.
- [measured] Mazes are hardest on both sides (about 0.75-0.85 valid on training mazes, about 0.95 on rooms).
- [hypothesis] The incomplete fit could come from too little capacity, too little training, or an input
  that does not determine the optimal action. The experiment does not separate these, and it is not proof
  that the network is too small.

**Limits.** Two seeds per configuration, so differences between configurations are descriptive. Labels are
optimal against P5, not against every evader (entry 19). The three test maps without a guarantee are
reported separately in the report.

**Decision.** Following the pre-written tree, the next step is diagnosis on the training maps, not a change
of the RL method: (1) can a larger or longer-trained network fit the trained states of a few maps exactly;
(2) do two states exist that look the same to the network but have no optimal action in common; (3) does
adding the network's own visited states, labelled by the oracle, raise the 0.70 in-episode rate.

### Entry 21. Why do the imitation networks fail on their own training maps? (three diagnostics)

**Question.** Entry 20 ended in the branch "training maps not ok". For that branch the author's decision tree
names four suspects to check before RL is changed: encoder capacity, optimisation, label consistency and
observation sufficiency. Three diagnostics were fixed in advance (`results/imitdiag/PROTOCOL.md`): D1 (can
the input tell the states apart; exact, no learning), D2 (can a longer-trained or larger network fit the
trained states), D3 (DAgger: let the network play, label the states it visits with the oracle, train on
them too). Tables: `results/imitdiag/TABLES.md`; reading: `results/imitdiag/REPORT.md`. **One seed
everywhere.** The test maps were not used. The validation maps were used for the monitoring column during
the D2 training runs (not for any choice reported here; all numbers are from the last epoch) and for one
final evaluation of the 24-map DAgger model.

**D1: observation and labels [measured, exact].** All 209,136,520 states of the 24 training maps were
enumerated for the three inputs. No two states give the same input, for the pair of ghosts or for one ghost
alone (0 collisions in all nine combinations). So the input is sufficient and the labels cannot contradict
each other. This is true by construction: the positions are one-hot planes and the wall plane differs for
every own cell and every map, so different states must give different inputs. D1 rules out missing
information and label conflicts only; it does not measure how easy the mapping is to learn. In 2.372% of the
on-trajectory states the two ghosts cannot choose independently, and the simple per-ghost rule gives a
non-optimal joint action in 0.370% of the on-trajectory states (710 of 192,000; about one in six of the
non-product states): a small extra difficulty for the per-ghost head, not the cause.

**D2: capacity and optimisation [measured].** 4-map subset (one map per family and border type), last epoch:

| network | epochs | valid, trained states | valid, held-out states | valid in its own episodes | catch rate vs P5 |
|---|---|---|---|---|---|
| existing (88k parameters), per-ghost | 40 | 0.958 | 0.910 | 0.784 | 0.440 |
| existing, per-ghost | 200 | 1.000 | 0.920 | 0.805 | 0.647 |
| wide (1.39M parameters), per-ghost | 60 | 1.000 | 0.932 | 0.812 | 0.655 |
| first conv stride 1 (0.31M), per-ghost | 60 | 0.999 | 0.922 | 0.774 | 0.532 |
| stride 1 and wider (2.48M), per-ghost | 30 | 0.999 | 0.922 | 0.786 | 0.512 |

The centralized head gives the same picture (catch 0.510-0.603). On these 4 maps the existing network fits
the trained states exactly when trained 200 epochs (it reaches 0.99 at epoch 50-55), so on 4 maps 40 epochs
was under-training and the architecture was not the limit. This does not carry over to the 24-map run of
entry 20: there the 0.93 can be training length or too many maps for 88k parameters (the reading fixed in
the protocol keeps both), and the existing network was never trained long on 24 maps. Larger networks only
fit faster; the wide network was picked for D3 by a margin of about one state in 57,612, which is a tie.
The idea that the stride-2 convolutions lose needed information is not supported. But a perfect fit is not enough: on new states of the same maps
every network stays at 0.91-0.93, in its own episodes at 0.76-0.81, and none catches P5 in more than 0.655
of the episodes.

**D3: DAgger [measured, before and after; the cause is not measured].** Four rounds, catch rate vs P5:

| run | network | catch rate, round 0 -> 4 | valid in its own episodes |
|---|---|---|---|
| 24 maps, per-ghost | existing | 0.381 -> 0.619 | 0.711 -> 0.778 |
| 4 maps, per-ghost | existing | 0.440 -> 0.723 | 0.784 -> 0.831 |
| 4 maps, centralized | existing | 0.510 -> 0.752 | 0.780 -> 0.857 |
| 4 maps, per-ghost | wide | 0.655 -> 0.943 | 0.812 -> 0.947 |
| 4 maps, centralized | wide | 0.603 -> 0.845 | 0.794 -> 0.909 |

The mean catch rate rose in every round of every run. Three runs were still rising clearly at round 4 (wide
per-ghost +0.073 in the last round; the existing network on 4 maps +0.073 and +0.035). The 24-map run and
the wide centralized run gained only about 0.013 in the last round, which is inside the noise (standard
error about 0.010 and 0.018). With the wide per-ghost network three of the four maps are at 0.970-1.000 and
the hardest one (`maze_nb_s1001`) went from 0.170 to 0.800. The existing network gains too, but it does not
fit the added states at 8-10 epochs per round (on 24 maps its valid rate on trained states fell from 0.953
to 0.942 and the loss stays near 0.20).

By the rule fixed in advance: the existing network on 4 maps reads "not a coverage problem", because its
in-episode valid rate rose by less than 0.10 (0.047 and 0.077); the rule did not foresee a catch rate that
rises by 0.24-0.28 at the same time, and both facts are reported. The wide network reads "coverage was the
main gap" for the per-ghost head (catch 0.943 >= 0.90) and "part of the gap, not all of it" for the
centralized head (catch 0.845, in-episode valid rate +0.115).

A control with the same extra epochs and no DAgger was not run. For the existing network more epochs alone
give 0.647 / 0.595 (D2, 200 epochs), against 0.723 / 0.752 with DAgger, so at most about +0.08 / +0.16 can
be credited to DAgger. For the wide network the loss was already 0.0009 at round 0, so DAgger is the likely
cause, but this is not measured. The held-out column of the DAgger tables is not strictly held out: the
collection leaves out only the benchmark starts, and 2-3% of the held-out states were also collected and
trained on. On the states never collected the wide per-ghost network goes from 0.933 to 0.950 (0.932 ->
0.952 on all), the other runs change by 0.002-0.004.

**Unseen maps [measured].** The 24-map DAgger model on the 6 validation maps: catch rate 0.059 before and
0.023 after, valid rate 0.586 -> 0.557 (on-trajectory) and 0.723 -> 0.717 (uniform). DAgger on the training
maps does not help on new maps. The protocol had named this as the expected result.

**What this shows.**
- [measured] Observation sufficiency and label consistency are ruled out (by construction). On 4 maps
  capacity is not what limits fitting the labelled states, and too few epochs was part of the problem. For
  24 maps this is open.
- [measured] Fitting the labelled states exactly leaves the policy far from the oracle. During the DAgger
  rounds the catch rate rose in every run.
- [hypothesis] The added states, not the extra epochs, cause that rise (control not run).
- [measured] Per-ghost and centralized heads do not differ in a consistent way (the per-ghost head is ahead
  in some arms, behind in others).
- [hypothesis] The main cause on the training maps was compounding errors: the network drifts into states
  the oracle never visits and has no labels there. Capacity matters for holding a correct policy on this
  larger set of states, not for fitting the original labels.
- [hypothesis] Near-oracle ghosts on the training maps are reachable with DAgger, a wider network and enough
  training. Shown so far: 0.943 on 4 maps, one head, one seed.
- [hypothesis] Unseen maps are a separate problem, about how the layout is represented and how many maps
  are seen. Nothing here tested it.

**Limits.** One seed. D2 and most of D3 use 4 of the 24 maps. The wide network with DAgger was not run on
24 maps, so capacity and the number of maps are confounded between the 0.943 and the 0.619. The existing
network started DAgger from the under-trained 40-epoch model, so part of its gain may be longer training
(200 epochs without DAgger gave 0.647 / 0.595). The control "wide network, same extra epochs, no DAgger"
was not run. The existing network was not trained long on 24 maps. No larger network was evaluated in
episodes on unseen maps; the monitoring column gives a valid rate of about 0.60 on validation-map states for
the wide network trained on 4 maps (0.57-0.61 for all 4-map arms), not better than the existing one. Catch
rates have a standard error of up to 0.05 per map.

**Deviations from the protocol** (full list in `results/imitdiag/REPORT.md`). The run was interrupted
during the second pool and resumed; finished jobs were skipped and the jobs in progress (the two wide DAgger
runs, the two single-map s1w2 runs) were run again from scratch with the same binary. It ended about 3 h 30
min after the first start (limit 3 h); nothing was cut. The run used `--tables`, `--data` and `--reg` because
it was made in a second checkout. The state sets hold 57,612 trained states on the 4 maps (protocol: 57,600).
The log files stay local (`*.log` is ignored by git).

**Decision (proposal, not done).** (a) Wide network + DAgger on all 24 training maps with more rounds; if
it gets near the oracle, use it to initialise RL and measure what fine-tuning does. (b) Treat unseen maps as
its own experiment (more maps and/or a layout-aware input or network). Both come before any decision about
graph networks, QMIX or PPO.

**Update (entry 22).** Three open items of this entry were run in experiment M1: the wide network with
DAgger on all 24 maps (catch rate 0.921; the fixed near-oracle rule was missed on the valid rate), the control
with the same extra training and no DAgger states (the DAgger states cause the gain), and the existing
network trained long on 24 maps (it fits the original states, 0.993, and loses the fit when the DAgger states
are added).

### Entry 22. Experiment M1: near-oracle imitation on the 24 training maps, with the missing controls

**Question.** Entry 21 left three things open: does the wide network with DAgger work on all 24 training
maps; does the gain come from the DAgger states or only from the extra training; can the existing 88k
network fit 24 maps when it is trained long. M1 runs six arms, one seed each, with the per-ghost head and the
ghost-centred + distance input: `w0` (wide network, 1.39M parameters, 60 epochs), `wd` (w0 + 6 DAgger rounds
of 8 epochs, 50 fresh starts per map and round), `wc` (w0 + the same number of gradient steps on the original
states only), and the same three for the existing network (`b200`: 200 epochs, `bd`, `bc`). Everything was
fixed in advance, also the reading rules and one rule for extending the run: `results/imitm1/PROTOCOL.md`.
Tables: `results/imitm1/TABLES.md`; reading: `results/imitm1/REPORT.md`. The test maps were not used. The
validation maps were used for the monitoring column of the two base trainings and for one final evaluation;
no decision read them. New in the tools: every job can be resumed with the same result, and a held-out state
that a DAgger collection visits is not trained on, so the held-out column is clean this time.

**What was done.** One uninterrupted run of about 8 hours on 4 cores (no resume in any arm). Final
evaluation: all 200 benchmark starts of every training map against P5, 4,800 episodes per arm.

**Result on the training maps [measured].** "Near-oracle" was fixed as: valid rate in own episodes >= 0.95
and catch rate >= 0.90.

| arm | valid, trained states | valid, held-out states | valid in its own episodes | catch rate vs P5 | lowest map | maps >= 0.90 |
|---|---|---|---|---|---|---|
| w0: wide, 60 epochs | 0.999 | 0.919 | 0.782 | 0.585 | 0.090 | 0 / 24 |
| wc: w0 + extra training, no DAgger | 1.000 | 0.919 | 0.785 | 0.645 | 0.115 | 7 / 24 |
| wd: w0 + DAgger, 6 rounds | 1.000 | 0.924 | 0.915 | 0.921 | 0.545 | 19 / 24 |
| b200: existing, 200 epochs | 0.993 | 0.880 | 0.718 | 0.482 | 0.090 | 0 / 24 |
| bc: b200 + extra training, no DAgger | 0.999 | 0.879 | 0.724 | 0.519 | 0.080 | 2 / 24 |
| bd: b200 + DAgger, 6 rounds | 0.953 | 0.893 | 0.812 | 0.710 | 0.120 | 7 / 24 |

Differences in catch rate (mean over the 24 maps, standard error over maps): wd - wc +0.276 (0.041);
wc - w0 +0.060 (0.017); bd - bc +0.191 (0.038); bc - b200 +0.036 (0.013); wd - bd +0.211 (0.030);
w0 - b200 +0.103 (0.022).

**The fixed rules, applied literally.**
- **Goal (R3): not reached.** `wd` has a catch rate of 0.921 (above 0.90) but a valid rate of 0.915 in its
  own episodes (below 0.95). No arm is near-oracle.
- **Extension: no.** The rule extended the run to 9 rounds only if the catch rate rose by at least 0.02 in
  round 6. It rose by 0.018 (0.904 -> 0.922 on the per-round benchmark).
- **DAgger states or extra training (R4): the DAgger states**, for both networks (differences above, more
  than 2 standard errors, controls not near-oracle). The extra training alone gives +0.04 to +0.06 and
  leaves the valid rate in own episodes where it was (0.782 -> 0.785, 0.718 -> 0.724).
- **Wide network fits 24 maps (R1): yes** (0.999). **Existing network fits 24 maps (R2): yes by the rule**
  (0.993 >= 0.99 in the final evaluation; the training monitor first passed 0.99 at epoch 165 of 200), so
  the 0.93 of entry 20 was training length.
- **Network size (R5, descriptive):** the wide arm is ahead by +0.103 after the base training and by
  +0.211 with DAgger. The arms also differ in the base training (60 against 200 epochs, final learning
  rate), so this is a difference between two arms, not a tested effect of size.

**Where a rule's verdict hides something.**
- [measured] The "no" of R3 is a miss on one of two thresholds; `wd` catches P5 in 4,421 of 4,800 episodes.
  The 4-map result of entry 21 (0.943 / 0.947) would also be "no" by this rule.
- [measured] The "no" of the extension rule is a mean over families. The mazes rose from 0.741 to 0.800 in
  round 6 (+0.059), while rooms and open maps were already at 0.98-0.99 and could not rise. The rule stopped
  the run while the only remaining problem was still improving (per-round benchmark, computed per family from
  `results/imitm1/wd/dagger_bench.csv`).
- [measured] The "yes" of R2 holds for the original 345,127 states only. With the DAgger states added, the
  existing network falls from 0.993 to 0.953 on those same states and reaches only 0.915 on the DAgger
  states (loss 0.16-0.19 in every round). The wide network holds 1.000 on both.

**Per map family [measured; means of 8 maps, computed from `results/imitm1/final/*.train.episodes.csv`].**

| family | w0 | wc | wd | b200 | bc | bd |
|---|---|---|---|---|---|---|
| maze | 0.283 | 0.304 | 0.801 | 0.219 | 0.234 | 0.481 |
| rooms | 0.759 | 0.837 | 0.983 | 0.650 | 0.693 | 0.866 |
| open | 0.713 | 0.794 | 0.979 | 0.578 | 0.630 | 0.783 |

All 16 rooms and open maps are at 0.935 or more for `wd`. The five maps below 0.90 are all mazes (0.545,
0.640, 0.700, 0.785, 0.880). The valid rate of `wd` in its own episodes is 0.882 on mazes, 0.954 on rooms and
0.935 on open maps.

**Unseen maps [measured; 6 validation maps, one evaluation].** Catch rate vs P5: w0 0.053, wc 0.044,
wd 0.062, b200 0.031, bc 0.012, bd 0.006. Valid rate on on-trajectory states: 0.651, 0.640, 0.607, 0.536,
0.537, 0.531. DAgger on the training maps does not help on new maps, as in entry 21. During the base training
of the existing network the valid rate on validation states fell from 0.690 (epoch 5) to 0.609 (epoch 200)
while the rate on trained states rose from 0.878 (epoch 5) to 0.993; the wide network stayed flat at about
0.69. The fall did not go on with more training: `bc` has the same validation rates as `b200` (0.537
against 0.536).

**What this shows.**
- [measured] With a wide network and DAgger the ghosts catch P5 in 0.921 of the benchmark episodes on all 24
  training maps (one seed). The strict near-oracle rule is not met.
- [measured] The DAgger states, not the extra training, cause the gain. This was a hypothesis in entry 21.
- [measured] The gain is on the states the model visits itself (valid 0.782 -> 0.915), not on new states of
  the same maps in general (held-out, never trained on: 0.919 -> 0.924).
- [hypothesis] This is what "compounding errors" predicts: the base model is wrong in states the oracle
  never visits, and labels for exactly those states fix it. The two columns agree with it; no separate test
  was made.
- [measured] The wide arm is ahead by +0.103 after the base training and by +0.211 with DAgger, and the
  existing network does not hold the original and the DAgger states together at 8 epochs per round.
  [hypothesis] Network size is the cause, and the second point is a limit of its size. The arms also differ
  in the base training, and more epochs per round were not tried.
- [measured] Mazes are the remaining gap, and they were still rising in the last round.
- [hypothesis] `wd` missed the rule because of the mazes, and more rounds or more maze starts would close
  it. Not tested; the protocol said in advance that `wd` gets a smaller DAgger dose per map than the 4-map
  run (16,227 DAgger states per map, 1.13 times the original states, against 1.6 times).
- [measured] Nothing here helps on unseen maps. During its base training the existing network got worse
  on validation states (monitoring column, one seed). [hypothesis] This is memorisation; the learning rate
  also changed over these epochs, and more training afterwards (`bc`) did not lower the rate further.

**Limits.** One seed per arm; standard errors are over maps, not over training runs. Training maps only. The
controls see every original state more often than the DAgger runs do (about 81 passes against 48 for the
wide network), which favours the controls. The two networks also differ in the base training (60 against 200
epochs). The per-family numbers and the reading "coverage of own states" were made after the results were
seen. Six validation maps, with most captures on one of them.

**Deviations from the protocol** (full list in `results/imitm1/REPORT.md`). None in rules, arms or settings.
The run was not interrupted and took about 8.0 hours (estimate 9-9.5). The first DAgger epoch of `wd` was
slower than estimated (346 s against 4.1-4.5 minutes), and so were all epochs of rounds 1-3; rounds 4-6
were faster, after the existing chain had ended. The DAgger jobs record another commit than the base
trainings because interim results were committed during the run; the source digest is the same.

**Decision (proposal, not done).** (a) The next milestone step, RL fine-tuning from the supervised model, can
be tried with `wd` although the strict rule was missed. This is a choice made after seeing the result and
must be stated as such. A practical problem comes first: the imitation network outputs action logits, not
Q-values, and the good model is the wide network, which the RL code does not use yet. (b) More DAgger rounds
or more starts per round on the mazes, as a new short experiment with a second seed. (c) Unseen maps stay a
separate question about representation and the number of maps.

**Update (entry 23).** Option (a) was run: RL fine-tuning from `wd` destroys the policy in every arm,
also with exact oracle targets and with a frozen body (entry 23).

### Entry 23. Experiment RL-init: RL fine-tuning from the imitation model

**Question.** The milestone step of entry 22: if DQN starts from the supervised model `wd` (catch 0.921 vs
P5 on the 24 training maps), does fine-tuning keep it, improve it or destroy it? And which part of RL is
responsible: exploration, credit assignment under the sparse reward, bootstrapping, or the step size? Using
`wd` although it missed the strict near-oracle rule was a choice made after M1, and the protocol says so.

**What was done.** The imitation network gives action logits, not Q-values. It was turned into a dueling
Q-network without changing its policy: the body and the logit head were copied, and
`Q = V + beta * (A - max A)` with a fixed small `beta` makes the greedy action the imitation action for any
value `V`. `V` is a new linear head, fitted in closed form (ridge regression) to the real returns of a
40,000-step warm-up. `beta` was fixed by rule, 0.005 / g with g the median gap of the two largest logits
(g = 15.84, so beta = 0.00032 and the Q gap of the median state is 0.005), because the least-squares
`beta` was noise. Ten arms, 300,000 steps with updates each, one seed (two for FT-TD), VDN, opponent P5:
FT-TD (3-step Double DQN, the question as asked), FT-MC (real returns, no bootstrap), FT-OR (exact oracle
values as targets: no bootstrapping and no return noise), FT-HI (lr 3e-4 instead of 1e-4), three
frozen-body arms (FT-OR-FZ, FT-TD-FZ, FT-MC-FZ: only the value and advantage heads learn), SCR (random
start, the E3 recipe, same wide network) and TANDEM (random start, every action taken by the frozen
imitation model). Benchmark: the 4,800 episodes of M1 at 14 snapshots per arm. Protocol, reading rules and
decision table fixed in advance: `results/rlinit/PROTOCOL.md`. Tables: `results/rlinit/TABLES.md`;
reading: `results/rlinit/REPORT.md`. One uninterrupted run of 581 minutes on 4 cores. The test maps were
not read; the validation maps were read once.

**Result on the training maps [measured].** The start network played all 4,800 benchmark episodes exactly
as `wd` (gate G0). Final catch rate = mean of the last two evaluations:

| arm | final catch (from 0.921) | verdict | catch after 2,000 steps | episodes identical to `wd` after 200 steps |
|---|---|---|---|---|
| FT-TD seed 0 / seed 1 | 0.171 / 0.121 | collapse / collapse | 0.796 / 0.771 | 0.754 / 0.737 |
| FT-MC | 0.204 | collapse | 0.894 | 0.819 |
| FT-OR (exact targets) | 0.218 | collapse | 0.861 | 0.756 |
| FT-HI (lr 3e-4) | 0.023 | collapse | 0.485 | 0.634 |
| FT-OR-FZ (exact targets, body frozen) | 0.250 | collapse | 0.919 | 0.988 |
| FT-TD-FZ | 0.522 | degrades | 0.921 | 0.991 |
| FT-MC-FZ | 0.217 | collapse | 0.920 | 0.981 |
| SCR (from scratch) | 0.001 | no learning | 0.000 | - |
| TANDEM (from scratch, expert data) | 0.003 | no learning | 0.000 | - |

With the body trained, the catch rate is measurably lower by 500-2,000 steps. With the body frozen it holds
for 10,000-25,000 steps and then breaks, and the curves swing (FT-OR-FZ: 0.682, 0.684, 0.271, 0.526,
0.133, 0.367 from 50,000 steps on). The discounted objective falls with the catch rate in every arm (by
0.29-0.60, SE about 0.02), so this is not "RL trades certainty for speed". Mazes lose almost everything
(0.80 -> 0.00-0.14 except FT-TD-FZ); rooms with borders and borderless open maps keep the most. TANDEM's data catch P5 in 862 of 1,000 training
episodes, and the network fits their values closely (absolute TD error 0.021 at the end, computed from
`td_log.csv`), yet its greedy policy catches 0.003.

**The fixed rules, applied literally.** Both FT-TD seeds collapse, so FT-TD is read as one arm. Decision
table: **rule 1** fires (FT-OR degrades: exact targets do not hold the policy; the cause is the value
representation or the optimisation), with the branch "FT-OR-FZ degrades too: even with the body frozen the
heads move the policy; the value error is larger than the action gaps in Q". By the rule, the other arms
are not read as evidence about targets. Rules 2-7 (credit assignment, bootstrapping, step size,
exploration) are not reached.

**Unseen maps [measured; 6 validation maps, one evaluation].** Every arm 0.000-0.043; `wd` itself 0.062.

**What this shows.**
- [measured] DQN fine-tuning destroys the supervised policy in this setup: every target, both learning
  rates, both FT-TD seeds. Nothing improves.
- [measured] Bootstrapping and the noise of sampled returns are not needed for the loss (exact targets lose
  as much), and neither is a changing shared body (the frozen-body arm with exact targets loses it too).
- [measured] The two sizes named by rule 1: the action gaps in Q are about 0.005 (by construction), the
  per-sample value error is about 0.11-0.16 (TD error of the start network 0.115; error against the exact
  values in the first 25,000 steps of FT-OR-FZ 0.135-0.164, computed from `td_log.csv`), about 20-35 times
  larger.
- [measured, read from the saved snapshots after the run] In the frozen-body arms the body is bit-for-bit
  unchanged, but the advantage head moved (relative change of its weights 0.34-0.73, more than in the
  full-body arms, 0.27-0.29), by about what steps of the size of the learning rate allow, and its bias terms
  change sign between snapshots while the catch rate swings.
- [hypothesis] The causal step has two parts that work together. (i) On samples with a non-greedy action
  the value error (about 0.1) is 100-300 times the action-quality term (`beta` times the logit difference,
  about 0.0005), so it sets the direction of the advantage update. (ii) The optimiser (Adam) scales every
  step to about the learning rate whatever `beta` is; with plain gradient descent the advantage head would
  hardly move. The frozen-body arms cannot tell the two apart. Still not measured: which states flip their
  action and whether the flips follow the sign of the value error.
- [measured] Rules 2-7 were not reached, so this run gives no reading on bootstrapping or credit
  assignment. [hypothesis] Their effect is hidden by the larger effect of the value step. Exploration is
  not tested (rule 5 not reached).
- [measured] From scratch, DQN learns nothing in 300,000 steps, also from expert-generated data.
  [hypothesis] For TANDEM two explanations fit and are not separated: the offline-RL problem (almost no
  non-expert actions in the data, so their values are never corrected) and the value-error-against-gap
  problem above. [measured] One observation supports the first: TANDEM's values of the taken actions
  (mean 0.76) agree with their own targets (mean signed TD error 0.00003) but are about 0.17 above the
  real returns of the same behaviour (0.590), the usual sign of estimates built on actions the data do not
  contain. It does not exclude the second.

**Limits.** One seed per arm (two for FT-TD); standard errors over maps. VDN only. The result is about this
conversion of a logit network into a Q-network (linear value head on imitation features, held-out
explained variance 0.12-0.19, fixed small `beta`, Adam); a larger `beta`, a pretrained value network or a
separate value network were not tried. The calibrated values are those of the eps 0.05 policy, not of the
greedy policy; the FT-OR oracle value is a lower bound because P5 breaks ties at random. The frozen-body
verdicts depend on which snapshots are last because the curves swing. SCR and TANDEM differ from the fine-tuning arms in start, schedule, learning rate and
combine.

**Deviations from the protocol** (full list in `results/rlinit/REPORT.md`). None in rules, arms or settings.
Measured speed 44.95 steps/s (51.5 before the freeze); the budget rule still gave 300,000 steps. The run took
581 minutes instead of about 6.4 h, inside the 12-hour budget. The main cause: the runner ran every
training-map evaluation of the first seven arms inside wave 2 (3 h 22 min after the training runs ended),
not only until the chain of frozen-body arms ended as planned; the evaluations took about 4.4 h in all.
SCR (30 steps/s) added about 1 h to wave 1; TANDEM's own delay was small. The extension
stage was not started; by its rule it was not due (8,490 s left, 10,274 s needed; computed for the report).
`STAMP` records one uncommitted path at the start. Which path is not known; the runner's own invocation
file is ruled out, because it is already in the recorded head commit. The source digest and the hashes in
`STAMP` are the same everywhere. The runs record four commit lines (one for the speed runs, which started
before the "run started" commit, and three because interim outputs were committed during the run), with
one source digest.

**Decision (proposal, not done).** (a) Do not fine-tune with value-based DQN from `wd` in this form.
Methods that keep the policy explicit or force the expert's action gap are the next candidates:
actor-critic / policy-gradient fine-tuning with a KL or behaviour-cloning anchor to `wd`; a large-margin
loss as in DQfD; advantage-weighted regression; a value network that does not share the policy body. A
first check for any of them: hold the policy for 300,000 steps with exact targets (the FT-OR setting).
(b) Measure the mechanism on the existing snapshots (logit gaps, argmax changes), and separate its two
parts with one short run: the frozen-body exact-target arm with plain gradient descent instead of Adam. (c) Entry 21 put this
experiment and unseen maps before any choice between graph networks, QMIX or PPO. This experiment is done;
its result argues for a method with an explicit, anchored policy (PPO-like) over another value
decomposition (QMIX) [hypothesis]. Unseen maps remain open.

## What we know and what we only suspect

| Statement | Status |
|---|---|
| On one map, RL ghosts beat the best scripted team against the minimax evader (seeds that learn: 0.86-0.97 for VDN vs 0.40) | measured (E1) |
| Learning on one map is unreliable: 2-3 of 10 seeds never start | measured (E1) |
| The three methods cannot be told apart with 10 seeds | measured (E1) |
| One-map skill does not transfer to other maps or other Pac-Man behaviours | measured (E1) |
| Training on 24 maps with the E1 setup gives random-level ghosts | measured (E3, 6 runs, validation) |
| The multi-map code has no bug | supported by audits, a byte-identical reproduction and 240,000 re-derived samples |
| Random ghosts never catch the minimax evader on the new maps (0 of 2,400) | measured |
| More reward, denser reward, or a distance input do not give transfer to unseen maps | measured (pilots A-D, ablation; one seed each) |
| The network memorises maps because it reads positions separately | hypothesis, consistent with the data |
| A ghost-centred view gives transfer to unseen maps against the random Pac-Man (0.53-0.59 vs 0.10-0.19) | measured (entry 15; one seed, VDN) |
| Switching to mostly uncatchable opponents destroys the learned skill; keeping catchable ones in the mix prevents it | measured (entry 16; one seed): no sudden collapse, but a slow erosion remains |
| The trained ghosts catch the pure minimax Pac-Man on unseen maps | not achieved so far (0.00-0.01 in every pilot) |
| The original E3 setup fails on the held-out test maps (0.001-0.003 vs 0.156 for scripted G4) | measured (entry 18; pre-registered evaluation) |
| A "seeing Pac-Man" reward helps | variant A: suggestive (+0.05-0.09, one seed); variant B: no visible effect (entry 17) |
| The optimal ghost behaviour against P5 cannot be learned by plain supervised imitation with the registered setup, even on the training maps (catch 0.27-0.36) | measured (entry 20; two seeds) |
| The input identifies every state and the optimal-action labels are consistent (0 colliding inputs in 209,136,520 states) | measured, exact; true by construction, says nothing about how hard the mapping is to learn (entry 21, D1) |
| The existing network can fit the labelled states of 4 maps exactly; 40 epochs was too few there | measured (entry 21, D2; one seed) |
| The existing network fits the labelled states of all 24 maps when trained 200 epochs (0.993), but not these plus the DAgger states (0.953) | measured (entry 22; one seed). That this is a limit of its size is a hypothesis: more epochs per round were not tried |
| A network that fits the labelled states exactly still catches P5 in only 0.51-0.66 of episodes on the same maps | measured (entry 21, D2; one seed, 4 maps) |
| During DAgger rounds the catch rate on the training maps rose (wide network, 4 maps: 0.655 -> 0.943; existing network, 24 maps: 0.381 -> 0.619) | measured before / after (entry 21, D3; one seed); the cause was measured later (next row) |
| The DAgger states, not the extra training, cause the gain (24 maps: +0.276 for the wide network, +0.191 for the existing one, against controls with the same gradient steps) | measured (entry 22; one seed, standard error over maps 0.04) |
| The failure on the training maps was mainly compounding errors plus under-training | hypothesis, now with the controls run: DAgger raises the valid rate in the model's own episodes (0.782 -> 0.915) and hardly the rate on new states of the same maps (0.919 -> 0.924) (entry 22) |
| Near-oracle ghosts on all 24 training maps are reachable with a wide network and DAgger | not reached by the fixed rule (entry 22; one seed): catch rate 0.921 (>= 0.90), valid rate in own episodes 0.915 (< 0.95). Rooms and open maps 0.98, mazes 0.80 and still rising in the last round. That more rounds close the gap is a hypothesis |
| The wide arm is ahead of the existing arm, more so with DAgger (0.585 against 0.482 after the base training, 0.921 against 0.710 with DAgger, 24 maps) | measured difference between two arms (entry 22; one seed). That network size is the cause is a hypothesis: the arms also differ in base training |
| DAgger on the training maps does not help on unseen maps (validation catch 0.059 -> 0.023) | measured (entry 21; one seed, existing network); again in entry 22 for both networks (all six arms 0.006-0.062) |
| During its base training the existing network gets worse on validation states (0.690 at epoch 5 -> 0.609 at epoch 200, while trained states rise to 0.993) | measured curve (entry 22; one seed, monitoring column). That this is memorisation is a hypothesis; the fall did not go on with more training afterwards (bc 0.537 against 0.536) |
| Per-ghost and centralized action heads perform the same in imitation | no consistent difference measured (entries 20, 21); not a tested equivalence |
| Ghosts will learn to inform each other | cannot happen in the current game (full view, no messages); needs partial observability |
| DQN fine-tuning from the imitation model keeps or improves it | no: measured the opposite (entry 23; one seed, two for the main arm). Every fine-tuning arm falls from 0.921 to 0.02-0.52 on the training maps (both main seeds 0.171 / 0.121) |
| The loss in fine-tuning comes from bootstrapping or from noisy sampled returns | not the cause needed: with exact oracle targets the policy is lost as well (0.218), also with the body frozen (0.250) (entry 23). Whether bootstrapping adds harm on top was not measurable |
| The loss comes from the value step: per-sample value errors (about 0.11-0.16) are about 20-35 times the action gaps in Q (about 0.005), and the optimiser (Adam) gives the advantage head full-size steps anyway, so fitting values reorders actions | the two sizes are measured, and the fixed decision rule points here (entry 23). The snapshots show the frozen body unchanged and the advantage head drifting. The causal step, and which of the two parts is needed, is a hypothesis (test: the frozen-body exact-target arm with plain gradient descent) |
| DQN learns a good policy from expert-generated data (TANDEM) | no in this setting (0.003 after 300,000 steps, data with 862 captures per 1,000 episodes; entry 23). Missing counter-factual actions or the value-error problem: not separated |
| From scratch the wide network learns against P5 with the E3 recipe in 300,000 steps | no (0.001; entry 23), as with the earlier 1M-step runs (about 0.02) |

Limits of the evidence: the pilots and the ablation used **one seed and one method (VDN)** each, and E1 showed
that seeds differ a lot. They are good enough to steer the work, not to make final claims. The imitation
diagnostics of entry 21 also used one seed, and mostly 4 of the 24 training maps. Experiment M1 (entry 22)
used all 24 training maps, but again one seed per arm. Experiment RL-init (entry 23) used one seed per arm
and two for the main arm.

---

## Open questions / next steps

1. **Catching the minimax Pac-Man on unseen maps.** The ghosts now chase on unseen maps but never corner a
   perfect evader. Candidates: longer training in the gentle mix, more seeds, the sight reward (variant A),
   and a slower curriculum. This is now the most important open question.
2. **Is the sight-reward gain real?** Repeat variant A with several seeds and the three methods, and test it
   against harder opponents.
3. **Why does the skill erode when uncatchable opponents are in the mix,** and how to stop it (for example a
   reward signal that still exists in episodes without a capture).
4. **Full re-run (called E3b)** with the three methods and several seeds on the best setup, evaluated with the
   same pre-registered protocol on the 18 held-out maps, next to the E3 baseline of entry 18.
5. **Mazes** are the hardest family for the trained ghosts (about 0.3 against the random Pac-Man); find out why.
6. **Partial observability and communication** (the author's "inform the others" idea): ghosts know Pac-Man's
   position only while one of them sees him. A possible extension; needs a design decision from the author.
7. **If the ghost-centred view is not enough:** change the network itself (for example wrap-aware convolutions
   and an output that depends less on absolute board positions).
8. **Reliability on one map:** why 2-3 of 10 seeds never start learning in E1, and whether a curriculum or
   shaping fixes it.
9. **Still not done from the original plan:** the exploitability of the learned policies, building the vendored
   Qt game (waits for the author's go-ahead), and the Qt demonstration that replays trained ghosts.
10. **Near-oracle ghosts on all 24 training maps (from entry 21).** Run in entry 22: catch rate 0.921, the
    strict rule missed on the valid rate (0.915 < 0.95), one seed. Still open: (a) the mazes (0.80, five maps
    below 0.90, still rising in the last round): more DAgger rounds or more starts per round on mazes, with a
    second seed; (b) the next milestone step, RL fine-tuning from this model, to measure whether it keeps,
    improves or destroys the behaviour. Starting it from a model that missed the strict rule is a choice the
    author has to make. To solve first: the imitation network gives action logits, not Q-values, and the good
    model is the wide network, which the RL code does not use yet. **(b) was run in entry 23:** DQN
    fine-tuning destroys it (see item 13).
11. **Controls missing in entry 21:** answered in entry 22. The wide network with the same extra training
    but no DAgger states gains +0.060, with them +0.336: the DAgger states cause the gain. The existing
    network trained long on all 24 maps fits the original states (0.993) but not the DAgger states as well.
    Not run: the existing network with more epochs per DAgger round.
12. **Unseen maps in imitation.** Even with oracle labels the networks do not carry over to new maps (valid
    rate about 0.56-0.72, catch 0.02-0.06 on validation maps). Candidates: more training maps, a layout-aware
    input or network (see item 7). This comes before choosing between graph networks, QMIX or PPO.
    Entry 22 confirms it with the wide network: 0.921 on the training maps, 0.062 on the validation maps.
    Entry 23: RL fine-tuning does not help there either (all arms 0.000-0.043).
13. **RL fine-tuning that keeps the supervised policy (from entry 23).** DQN fine-tuning from `wd` loses the
    policy in every arm, also with exact targets and a frozen body; the fixed rule points at the value step
    (value error about 0.1 against action gaps of about 0.005). Candidates, each to be checked first in the
    exact-target setting: actor-critic / policy-gradient fine-tuning with a KL or behaviour-cloning anchor to
    `wd`; a DQfD-style large-margin loss that enforces the expert's action gap; advantage-weighted
    regression; a value network that does not share the policy body. Cheap before that: measure on the
    existing snapshots (`runs/rlinit/`) how the logit gaps shrink and which states change their action, and
    run the frozen-body exact-target arm with plain gradient descent to see whether the optimiser is a
    necessary part of the loss.
14. **Graph networks, QMIX, PPO.** Entry 21 put two things before this choice: RL initialisation from the
    imitation model (done, entry 23) and unseen maps as their own experiment (still open). Entry 23 bears on
    the choice: QMIX keeps the same Q-value step that failed here, while PPO keeps the policy explicit and
    can be anchored to the imitation model [hypothesis]; a graph network belongs to the unseen-maps question.

---

## Glossary

Terms that are explained where they first appear in the text (for example the three methods, the distance plane,
the ghost-centred view) are not repeated here.

| Term | Meaning |
|---|---|
| **Reinforcement learning (RL)** | Learning by trial and error: the agent acts, receives rewards, and adjusts its behaviour to collect more reward. |
| **Sparse reward** | A reward that is zero almost all the time. It is honest but hard to learn from. |
| **Discount (gamma = 0.99)** | A reward one step later counts 0.99 times as much. It makes early captures better than late ones. |
| **Q-value** | The network's estimate of the total future reward if the ghost takes a given move now. |
| **Double DQN** | A DQN variant that reduces over-optimistic value estimates by using two networks for the target. |
| **Target network** | A slowly updated copy of the network used to compute learning targets. Here it is copied every 100 updates. |
| **Dueling head** | A network output that splits "how good is this position" from "how much better is each move". |
| **Adam** | The optimiser used here: it adjusts the step for every weight separately, so each step has about the size of the learning rate however small the gradient is. Plain gradient descent instead takes steps in proportion to the gradient. |
| **Ridge regression** | Fitting a straight-line (linear) model by least squares with a small penalty on large weights; it has a closed-form solution, so no training loop is needed. |
| **Offline RL** | Learning from a fixed set of recorded data without trying new actions. Actions that are missing from the data never get their values corrected, so the estimates for them can be badly wrong. |
| **Behaviour cloning** | Plain supervised imitation: train the network to choose the action the expert chose. |
| **KL penalty** | A loss term that punishes the policy for moving away from a reference policy (here the imitation model); KL is a standard measure of how different two probability distributions are. |
| **Actor-critic / policy gradient** | Methods that keep an explicit policy (the actor) and change it in the direction that raises the expected reward; a separate value estimate (the critic) only says how good an action was. PPO is one of them. |
| **Large-margin loss (DQfD)** | A loss that keeps the value of the expert's action above every other action by a fixed margin; used in "Deep Q-learning from Demonstrations" (DQfD). |
| **Advantage-weighted regression (AWR / AWAC)** | Supervised imitation in which each example counts more when its action turned out better than average. |
| **n-step return (here 3)** | The learning target looks 3 steps ahead before using the network's own estimate, so reward information travels back faster. |
| **Epsilon** | The probability of a random move. High at the start of training (exploration), 0.05 later. |
| **Scripted / heuristic** | A fixed hand-written rule, with no learning (for example "walk the shortest path to Pac-Man"). |
| **Minimax evader (P5)** | The strongest scripted Pac-Man used here: it picks the move that keeps it alive longest against well-playing ghosts. |
| **P1, P3, P5-eta** | Other Pac-Man scripts: P1 moves randomly; P3 flees from the nearest ghost; P5-eta is P5 with a chance of a random move. |
| **Training / validation / test** | Data used to learn / to choose settings and checkpoints / to report final numbers. Test maps and starts are never used for the first two. |
| **Generalisation (transfer)** | Whether a skill learned in training also works in new situations, here on unseen maps. |
| **Potential-based shaping** | A special form of shaping that provably does not change which strategy is best. |
| **Reward farming** | Collecting a bonus reward forever without doing the real task (for example watching Pac-Man but never catching him). |
| **Full / partial observability** | Full: every ghost sees the whole board. Partial: a ghost only knows part of it, for example Pac-Man's position only when in sight. |
| **Pre-registration** | Writing down the tests and decision rules before seeing the results, so the analysis cannot be bent afterwards. |
| **Ablation** | An experiment that switches ingredients on and off one by one to see which one matters. |
| **Hypothesis H1, H2, H3** | The three questions fixed before E1: VDN vs the scripted baseline; VDN vs Shared DQN; Shared vs Independent DQN. |
