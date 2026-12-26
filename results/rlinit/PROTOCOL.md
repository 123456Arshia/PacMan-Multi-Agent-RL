# Experiment RL-init: RL fine-tuning from the imitation model. Protocol (pre-registration)

Written before the run. Section 10 lists what was run before this file was frozen (unit tests,
speed measurements, one check of the start network, a smoke of the whole pipeline into scratch
directories). The budget `N` is fixed by the rule of section 5 at the start of the run and written
to `STAMP`. After that nothing in this file or in `STAMP` is changed.

## 1. Question and background

Where the project stands (`docs/RESEARCH_LOG.md`, entries 17-22):

* DQN from scratch on the 24 training maps catches the benchmark evader P5 in about 0.02 of the
  episodes.
* A wide per-ghost network trained by supervised imitation of the exact oracle plus DAgger
  (`results/imitm1/models/wd_last.pt`, 1.39M parameters, experiment M1) catches P5 in **0.921** of
  the benchmark episodes on the same 24 maps, and 0.915 of its decisions in its own episodes are
  optimal.
* Nothing generalises to unseen maps. This experiment does not address that.

**Question.** If DQN starts from this imitation model: does fine-tuning keep it, improve it or
destroy it? And which part of RL is responsible: exploration, credit assignment under the sparse
reward, bootstrapping, or the step size (stability)?

Note on the start model. By the fixed rule of M1 the model is *not* "near-oracle" (its valid rate
in own episodes is 0.915, the rule asked for 0.95). It is used here because "use that model as the
initialisation" is the stated next milestone, not because it passed.

The imitation network gives action **logits**, not Q-values. Section 3 says how it becomes a
Q-network without changing its policy.

No GNN, QMIX or PPO is involved. Only the VDN learner is used (as in all E3 runs).

## 2. Hard rules

* The 18 test maps are never read.
* The 6 validation maps are read once: one final evaluation of the last snapshot of every arm and
  of the imitation model. Descriptive only; no decision reads a validation number. The trainer's
  own validation is switched off (`val_every=0`).
* The benchmark is the one of M1: 200 protocol-R starts on each of the 24 training maps against P5
  (4,800 episodes, `maps/e3/imit_train_set.txt`), greedy policy, H = 100, eval seed 0.
* Training never starts an episode from a benchmark start: `exclude_starts` = the 24 files
  `maps/e3/starts/<map>_imit_train.txt`.
* No arm, seed or setting is added after results are seen, except by the extension rule of
  section 8.

## 3. Initialisation (no gradient step; the policy is unchanged)

**Network.** The RL dueling network with the same body as the imitation network:
`net_width=4 net_fc=256`, observation `ego+dist`, one network shared by both ghosts, VDN.

* `conv1`, `conv2` and `fc` are copied from the imitation model.
* The advantage head (256 -> 4) is a copy of the imitation model's logit head, not scaled.
* The value head (256 -> 1) is new.

**Max combine** (`combine=max`):

    Q_i(o, a) = V(o) + beta * ( A(o, a) - max over legal a' of A(o, a') )

* `beta` is a fixed scalar stored with the network. It is not trained.
* Every greedy choice is the legal argmax of the raw `A` (ties: lowest index). So the greedy
  policy is the imitation policy for every `V` and every `beta > 0`.
* `Q_i(o, greedy action) = V(o)`.
* The weights stay at logit scale, so the first optimiser steps cannot reorder actions through
  rounding.

**Closed-form calibration** (`calibrate=1`, `src/rl/calibrate.hpp`):

1. Warm-up: 40,000 joint steps with no update. The initialised network itself acts with eps 0.05
   per ghost, against P5, on the 24 training maps, from protocol-R starts.
2. For every stored step of a finished episode the real return is `G = gamma^tau` (the capture
   comes `tau` steps later) or 0 (timeout).
3. Model: `G ~ sum_i [w . f(o_i) + b] + beta * sum_i Delta_i`. `f` are the 256 features after the
   FC layer. `Delta_i = A(o_i, a_i) - max_legal A(o_i, .)` is 0 for the greedy action and negative
   otherwise.
4. `beta` is fixed by rule: `beta = 0.005/g`, where `g` is the median gap between the two
   largest legal logits on the warm-up rows (`calib_beta=floor`). So the Q gap of the median
   state is 0.005, about half the value of one step of capture delay. Reason: in the pre-freeze
   checks the least-squares `beta` was noise (-0.00012 with warm-up seed 0, +0.00103 with seed 7,
   same model and settings), so a fitted `beta` would give the two FT-TD seeds different start
   scales. `beta_ls` (the least-squares value in the 258 unknowns `w`, `b`, `beta`) is still
   computed and reported.
5. Ridge least squares for `w` and `b` with `beta` fixed (target `G - beta * sum_i Delta_i`):
   normal equations in double precision, ridge 1e-3 x (mean diagonal) on `w` only. 80% of the
   episodes are fitted, 20% are held out (every fifth episode). `value.weight = w`,
   `value.bias = b`. The target network is a copy. Every fine-tuning arm calibrates on its own
   warm-up (the same rule; `w`, `b` and `g` differ a little between warm-up seeds).
6. `calib.txt` records: rows, episodes, `beta_ls`, `beta`, `beta_rule=floor`, `g`, explained
   variance (fit and held-out), mean return, min and max of `Q_tot`.

**Gate G0 (hard).** The start network (after calibration, before any update) must play all 4,800
benchmark episodes exactly as the imitation model: the same outcome and the same length for every
start. The reference episodes must also equal the registered M1 evaluation
(`results/imitm1/final/wd.train.episodes.csv`). A mismatch is a bug: the run stops.

**Diagnostic `td0`** (descriptive). The settings of FT-TD seed 0 with `lr=0` for 20,000 steps
after the warm-up, logging the signed and the absolute TD error. A mean signed error above +0.02
is flagged in the tables as "start values not consistent with the TD targets".

## 4. Arms

Common to all arms: wide network, observation `ego+dist`, k = 2, VDN, Double DQN, opponent P5 in
every episode, the 24 training maps, gamma 0.99, H 100, batch 64, replay 100,000, one update every
4 joint steps, target copy every 100 updates, Huber loss (delta 1), gradient clip 10, a fresh Adam
optimiser, the divergence guard of E3, 1 thread. Every arm runs **N joint steps with updates**
after its warm-up (N from section 5).

| arm | start | target | who acts / eps | lr | combine | seeds | what it isolates |
|---|---|---|---|---|---|---|---|
| REF | imitation model, unchanged | - | - | - | - | - | the reference: 0.921 / 0.915 |
| **FT-TD** (main) | imitation model + calibration | 3-step Double DQN | own policy, eps 0.05 constant; warm-up 40,000 at eps 0.05 | 1e-4 | max, beta | 0, 1 | the question as asked |
| FT-MC | same | real return (`nstep=100`, no bootstrap) | same | 1e-4 | max, beta | 0 | bootstrapping (against FT-TD) |
| FT-OR | same | exact oracle value of the taken joint action | same | 1e-4 | max, beta | 0 | network and optimiser with noise-free targets; credit assignment (against FT-MC) |
| FT-HI | same | 3-step | same | 3e-4 (the E3 value) | max, beta | 0 | step size / stability |
| SCR | random init | 3-step | own policy, the E3 schedule: warm-up 5,000 random, eps 1 -> 0.05 over 100,000 | 3e-4 | mean (the existing one) | 0 | exploration: the existing recipe, same network and budget |
| TANDEM | random init | 3-step | all actions from the frozen imitation model at eps 0.05; warm-up 5,000 | 3e-4 | mean | 0 | good data without exploration (one difference from SCR: who acts) |
| FT-OR-FZ | as FT-OR, body frozen | as FT-OR | as FT-OR | 1e-4 | max, beta | 0 | FT-OR with the body (`conv1`, `conv2`, `fc`) frozen: only the value and advantage heads learn. Does the policy move because fitting the value changes the shared body? |
| FT-TD-FZ | as FT-TD, body frozen | 3-step | as FT-TD | 1e-4 | max, beta | 0 | bootstrapping, with the body fixed |
| FT-MC-FZ | as FT-MC, body frozen | `nstep=100` | as FT-TD | 1e-4 | max, beta | 0 | credit assignment, with the body fixed |

* **lr 1e-4** for the fine-tuning arms is the last learning rate of the DAgger training. FT-HI
  tests the E3 value.
* **FT-OR target.** For a stored state `s` (step `t`) and the joint action `j` that was taken:
  `y = gamma^worst[j]` if `worst[j] + 1 <= H - t`, else 0. `worst[j]` is the forced capture time
  after this step from the P5 simultaneous-game table of the map (0 if every branch captures now;
  infinite if some branch is not forced). `y` replaces the target of the team value. FT-OR is a
  control with exact targets, not an RL method.
* **FT-MC detail.** A row that starts inside the episode that is still being played ends at the
  newest stored step and bootstraps from there. This concerns at most 100 of at least 40,000
  stored steps.
* **The frozen-body arms (FT-OR-FZ, FT-TD-FZ, FT-MC-FZ).** Added after the review (section 10):
  fitting the value through the body that the value and the advantage share moves the policy,
  whatever the targets are (seen with exact oracle targets). With the body frozen only the value
  head (linear in the imitation features) and the advantage head learn, so the policy can only
  move through the advantage head. These arms split rule 1 of section 8 and, if FT-OR-FZ holds,
  compare the three targets in a setting where the policy is not moved by the shared body. They
  are cheap (no gradient through the body; 220 joint steps per second for FT-OR-FZ in the check)
  and run one after the other on the 4th core of wave 2. Config key `freeze_trunk=1`. One seed
  each.
* **Second seed.** Only FT-TD has one.
* **Drop order if time is short:** TANDEM, then FT-HI, then FT-TD seed 1. FT-TD seed 0, FT-MC,
  FT-OR, the three frozen-body arms, SCR and gate G0 are never dropped.

Configs: `configs/rlinit_template.cfg` (FT-TD) and the overrides in `configs/rlinit_jobs.txt`.

## 5. Budget rule

The runner's first stage runs 4 FT-TD processes side by side (1 thread each; 3,000 steps with
updates after a warm-up of 2,000) and reads each one's joint steps per second after the warm-up.
The rule is applied once to the slowest of the four and written to `STAMP`.

| measured speed (steps/s) | N for every arm | arms |
|---|---|---|
| >= 24 | 300,000 | all |
| 16 - 24 | 200,000 | all |
| 8 - 16 | 100,000 | wave 2 runs only FT-TD seed 1, FT-HI and the frozen-body arms (TANDEM dropped) |
| < 8 | - | stop and report (flag F1, section 9) |

## 6. Time plan (4 cores)

Measured before the freeze (section 10), 4 processes side by side with 1 thread each:

* 51.5 - 52.2 joint steps per second after the warm-up, per process. That is 13.4 gradient steps
  per second (75 ms per update at batch 64 for the 1.39M-parameter network). The plan had assumed
  about 36 steps per second.
* Warm-up steps (acting only): about 1,100 steps per second.
* Start-up of a training process: about 100 s (it builds the P5 tables of the 24 maps; again
  after every resume).
* One evaluation of the 4,800 benchmark episodes: 254 s on a free core (137 s of episodes, the
  rest are the P5 tables of the maps). The plan had assumed 132 s.
* Frozen-body arms (measured after the review, side by side with two full FT-TD runs): FT-TD-FZ
  and FT-MC-FZ about 115 joint steps per second, FT-OR-FZ about 220.

With this speed the budget rule gives N = 300,000 (the rule is applied again at the start of the
run; that measurement is the one that counts).

| stage | content | wall time at the measured speed |
|---|---|---|
| speed | 4 short runs, budget rule | 3 min |
| gate | warm-up and calibration of FT-TD seed 0, benchmark of REF and of the start network | 12 min |
| wave 1 | FT-TD s0, FT-MC, FT-OR, SCR | 1.7 h (300,000 / 51.5 s, plus start-up and warm-up) |
| wave 2 | FT-TD s1, FT-HI, TANDEM (1.7 h); on the 4th core the chain `td0` (9 min), FT-OR-FZ (26 min), FT-TD-FZ (46 min), FT-MC-FZ (46 min); when the 3 training runs end, evaluations of the finished arms on those 3 cores until the chain ends (about 17 of 98) | 2.1 h |
| eval | the remaining evaluations (about 123 of 140 snapshots, 4 at a time), 11 on the validation maps, tables | 2.4 h |
| total | | about 6.4 h |

If the run-time speed is lower, the rule keeps a wave between 2.3 and 3.5 h (N = 300,000 at 24 -
36 steps/s, 200,000 at 16 - 24, 100,000 at 8 - 16): the total is then about 7.5 to 10 h. The
extension of section 8 (two more runs and their evaluations) takes about 2.2 h at the measured
speed; the rule of section 8 decides whether it fits.

Memory, measured: the FT-OR process 1.1 GB (it also holds the simultaneous-game tables; so does
FT-OR-FZ), an evaluation 0.2 GB; the other training processes are below FT-OR. Four processes fit
easily in 15 GB.

The run is resumable (`scripts/run_rlinit.sh`, section 11). A restart of the machine costs the
work since the last checkpoint (at most about 10,000 joint steps per run) plus the start-up.

## 7. Measurements

* **Snapshots** at these joint steps after the warm-up: 0, 200, 500, 1,000, 2,000, 5,000, 10,000,
  25,000, 50,000, 100,000, 150,000, 200,000, 250,000, 300,000 (cut at N; N is always included).
  The early ones (200, 500, 1,000) were added after the review: the pre-freeze checks showed the
  policy moving within the first 2,000 steps. A run that stops
  with `FAILED_divergence` also writes a snapshot at its last step.
* **Per snapshot:** all 4,800 benchmark episodes (`pm_imit episodes`, greedy). Reported:
  * catch rate per map and its mean over the 24 maps;
  * valid rate in own episodes (decisions in the oracle's optimal set, among the decisions in
    forced states; pooled over the maps);
  * mean capture time of the caught episodes;
  * "the RL objective": mean of `gamma^(T-1)` over all episodes (0 for a timeout);
  * "same as REF": the fraction of episodes that are identical to the imitation model's (same
    outcome and length). It shows whether the policy moved at all.
* **From the trainer:** `train_log.csv` (loss, fitted min / mean / max, gradient norm, captures
  in the last 1,000 training episodes) and `td_log.csv` (signed and absolute TD error).
* **Validation maps:** `maps/e3/val_set.txt`, once, the last snapshot of every arm of the main
  run and REF. The extension arms of section 8 (FT-MC seed 1, SCR seed 1) are **not** evaluated
  on the validation maps; the tables say so.

## 8. Fixed reading rules

The reference of an arm is its own step-0 snapshot (for the fine-tuning arms this is the
imitation policy, by G0). For map m: `d_m = catch_m(arm) - catch_m(reference)`. `D` = mean of
`d_m` over the 24 maps. `SE` = standard deviation of `d_m` / sqrt(24). The verdict uses the mean
of the **last two** evaluations (a run that stopped with `FAILED_divergence`: its last snapshot).

| verdict | rule |
|---|---|
| improves | D >= +0.02 and D >= 2 SE |
| degrades | D <= -0.02 and D <= -2 SE |
| collapse | degrades, and the catch rate is below half of the start |
| no change | anything else |
| transient damage | some earlier evaluation has D <= -0.05 and D <= -2 SE, but the final verdict is "no change" or "improves"; the step of the lowest point is reported |

* A run that stops with `FAILED_divergence` counts as "degrades" (stability), with its last
  measured catch rate. This is checked before any other verdict.
* The valid rate is reported with the same formulas but gives no verdict.
* **Objective check.** If the catch rate degrades while the mean `gamma^(T-1)` rises by at least
  2 SE, the reading is "RL follows its discounted objective (speed over certainty)", not
  instability. (The reward discounts; the catch rate does not.)
* **SCR and TANDEM:** "learns" = final catch rate >= 0.25; "no learning" = below 0.05.
* **Seeds.** Standard errors are over maps, not over runs. Every verdict means "in this run".
  For FT-TD both seeds are printed; a claim about FT-TD needs both to agree. In the decision
  table "FT-TD degrades" means both seeds degrade, "FT-TD holds" means neither degrades, "FT-TD
  improves" means both improve. If the seeds disagree, every rule that reads FT-TD does not
  match (rules 3, 4, 5, 6, 7). If seed 1 was not run (budget rule), seed 0 alone is used.

**Decision table (the first rule that matches).** "Holds" = the verdict is not "degrades" or
"collapse".

1. FT-OR degrades: exact targets do not hold the policy. The cause is the value representation or
   the optimisation (Q gaps of about 0.005, additive team value, online data). The other arms are
   then not read as evidence about targets. FT-OR-FZ splits it:
   * FT-OR-FZ degrades too: the heads alone move the policy (the value error is larger than the
     action gaps in Q).
   * FT-OR-FZ holds: the policy moves because fitting the value changes the shared body. The
     targets are then read on the frozen-body arms (one seed each): FT-MC-FZ degrades -> credit
     assignment (noise of the sparse sampled return); FT-MC-FZ holds and FT-TD-FZ degrades ->
     bootstrapping; both hold -> with a fixed body none of the three targets breaks the policy.
2. FT-OR holds, FT-MC degrades: the noise of the sparse sampled return (credit assignment), not
   bootstrapping.
3. FT-OR and FT-MC hold, FT-TD degrades: bootstrapping. If `td0` was flagged, add "the start
   values were not TD-consistent".
4. FT-TD holds or improves, FT-HI degrades: step-size instability; the E3 learning rate is too
   rough.
5. All fine-tuning arms (FT-TD, FT-MC, FT-OR, FT-HI) hold or improve, and SCR shows no learning: RL can keep a good policy but
   cannot find it. TANDEM then splits this: if TANDEM learns, exploration was the blocker; if not,
   value learning from the sparse reward fails even with good data (with the coverage caveat of
   section 9).
6. FT-TD improves: the answer is "improves"; reported by map family (mazes are the open gap).
7. FT-MC degrades and FT-TD does not: Monte Carlo variance; reported as such.

**Extension rule.** The budget is 12 hours, counted from the date in `STAMP`. After the eval
stage, the extension (FT-MC seed 1 and SCR seed 1 side by side, with the same settings, and their
evaluations on the training maps) is run only if the time left is more than `N / speed_min + 1 h`
(one wave at the measured speed, plus 1 h for start-up, warm-up and evaluations). The stage
`extend` checks this itself and writes the numbers to `EXTENSION.txt`. Nothing else is added.

## 9. Limits (to be stated with the results)

* One seed (two for FT-TD). VDN only; no independent or shared-DQN fine-tuning arm (flag F2).
* N steps is short. "No change" says nothing about later. SCR at this budget is "the same network
  and the same budget"; the earlier 1M-step runs from scratch (catch about 0.02) are cited next
  to it.
* The fine-tuning arms use the max combine with beta and lr 1e-4. SCR and TANDEM use the E3
  recipe (mean combine, lr 3e-4). So SCR differs from FT-TD in the start, the eps schedule, the
  learning rate and the combine. The combine is needed so that step 0 equals the imitation policy
  exactly; FT-HI covers the learning rate.
* **The start is policy-exact but not stable.** The value and the advantage share the body
  (`conv1`, `conv2`, `fc`). The calibrated value is a linear head on the imitation features and
  fits poorly (held-out explained variance about 0.18), so the per-sample error is about
  0.08 - 0.15, which is 5 - 30 times the action gaps in Q (about 0.005). The value error trains the
  body at full strength. Adam scales every step to about `lr` whatever `beta` is, so a small
  `beta` does not make the policy move slowly. In the pre-freeze checks (section 10) the greedy
  policy moved within a few hundred updates in every fine-tuning arm, also with exact oracle
  targets. So a "degrades" verdict in all fine-tuning arms is first a statement about this
  initialisation (shared body, small action gaps, Adam), not about bootstrapping or credit
  assignment; that is why rule 1 comes first and the frozen-body arms are there to split it. The "same as REF"
  fraction and the early snapshots show when the policy moved.
* The calibrated values are those of the eps 0.05 policy, not of the greedy policy.
* The value head is linear in the features of a network that was trained to ignore the time
  feature. It may fit poorly; the explained variance is reported.
* The oracle value of FT-OR is a lower bound of the best value against P5 (P5 breaks ties at
  random), so its targets differ a little from the calibrated values at step 0.
* VDN cannot represent optimal sets that are not products of per-ghost sets (2.37% of states).
* A failure of TANDEM can also mean that the data covers too few non-expert actions.
* The reward discounts and the catch rate does not.

**Flags that need a decision by the project owner** (conservative defaults are used):

* **F1.** If the wide network runs below 8 steps/s, only the 88k network from `bd_last.pt` (start
  0.710, not 0.921) would fit the time. That is another experiment. Default: stop and ask.
* **F2.** VDN only. A shared-DQN fine-tuning arm would need one more slot. Default: not run.
* **F3.** No new model file is committed. `SHA256SUMS` of the snapshots and `calib.txt` are kept
  in `results/rlinit/`; the snapshots stay in `runs/`.

## 10. What was run before this file was frozen

Nothing below is a result of the experiment. All outputs went to scratch directories, not to
`results/rlinit/` or `runs/rlinit/`.

1. **Unit tests.** `ctest -LE slow` in `build/imitdiag`: 6 of 6 passed, including the 9 new tests
   of `tests/test_rl_rlinit.cpp` (the defaults are unchanged; the initialised network acts as the
   imitation network on 1,200 states for beta 1 and 0.002; the max combine; the calibration
   recovers planted values; `nstep = H` rows are real returns; the oracle target; the trainer's
   warm-up acts as the imitation model on 2,400 visited states; the frozen behaviour policy; a
   run stopped at checkpoints and resumed gives the same logs and snapshot files).
2. **Defaults are bit-identical.** `configs/smoke.cfg` runs (VDN and independent, `ego+dist`)
   with the new binary and with a binary built from the previous commit: `train_log.csv`,
   `val.csv` and all snapshot tensors are equal.
3. **The start network (the check of gate G0, real settings).** Warm-up of 40,000 steps and the
   calibration, then all 4,800 benchmark episodes: 4,800 of 4,800 episodes are identical to the
   imitation model's; catch rate 0.9210 for both; the reference episodes equal the registered M1
   evaluation. Calibration on 39,913 rows of 748 warm-up episodes (650 captures, mean return
   0.590): least-squares beta -0.00012, so beta is the lower clamp 0.005 / g = 0.00032 with
   g = 15.8 (the imitation logits are very peaked); explained variance 0.245 on the fitted and
   0.186 on the held-out episodes; `Q_tot` between -0.14 and 1.43. The gate is run again by the
   runner at the start of the experiment.
4. **Speed and memory.** Section 6.
5. **Smoke of the whole runner, before the review** (`scripts/run_rlinit.sh --smoke`: every
   stage, every arm, 1,200 steps with updates, evaluations on 10 starts of 2 training maps; two other training maps stand
   in for the validation maps, which were not read). Three runs: one straight; one with a TERM
   signal to one training process and, after the restart, a KILL signal to another (and a second
   runner started on the same work directory, which was refused); one more straight run after the
   last script change. The interrupted run gave the same `train_log.csv`, `td_log.csv`,
   `calib.txt`, snapshot tensors and evaluation CSVs as the straight run, for every arm
   (2 resumes each for the two interrupted arms).
6. Seen in the smoke and not to be read as a result (20 episodes, a calibration on 2,400 rows):
   the fraction of episodes identical to REF was already 0.45 - 0.75 after 100 - 300 updates in
   the fine-tuning arms. The body of the network is shared by the value and the advantage head,
   so the policy can move although beta is small.
7. One change against the plan's assumptions, fixed here before the run: the plan expected about
   36 steps per second and 2.2 minutes per evaluation; the measured values are in section 6. The
   arms, N and the rules were not changed.
8. **Review before the freeze, and the changes it caused.** Checks on 50 benchmark starts of each
   of the 24 training maps (1,200 episodes; "same" = episodes identical to the imitation
   model's). Real settings (40,000-step warm-up, calibration, lr 1e-4).
   * By the reviewer (seed 7, the clamped least-squares beta = 0.00103): FT-TD after 200 / 500 /
     2,000 steps: same 944 / 771 / 386 of 1,200, catch 0.914 / 0.908 / 0.723 (start 0.924).
     FT-OR after 500 / 2,000 steps: same 779 / 553, catch 0.903 / 0.851. The least-squares beta
     was +0.00103 here and -0.00012 with seed 0.
   * Repeated after the changes (seed 0, `calib_beta=floor`, beta 0.00032):
     FT-OR after 200 / 500 / 2,000 steps: same 907 / 782 / 580, catch 0.915 / 0.904 / 0.868
     (valid 0.914 / 0.912 / 0.895). FT-OR-FZ (body frozen): same 1,190 / 1,172 / 1,138, catch
     0.924 / 0.924 / 0.925 (valid 0.917 / 0.916 / 0.915). Start network and REF: catch 0.924,
     valid 0.916, 1,200 of 1,200 identical. Absolute TD error after 2,000 steps: 0.146 (FT-OR),
     0.157 (FT-OR-FZ).
   * Changes: beta fixed by rule (section 3); the frozen-body arms (section 4); snapshots at 200,
     500 and 1,000 steps (section 7); the limit "policy-exact but not stable" (section 9); in the
     reading rules a diverged run is "degrades" before any other verdict and is read on its last
     snapshot, FT-TD in the decision table needs both seeds, rule 1 is split by the frozen-body
     arms, the extension rule checks the time left, extension arms get no validation evaluation
     (section 8); the runner waits only for its own jobs, handles a signal also while a single
     training run is going on, and writes the commit and file hashes to `STAMP` (section 11).
   These numbers are from short runs on 1,200 episodes and are not results of the experiment.
9. **Tests and smoke after the review.** `ctest -LE slow` in `build/imitdiag`: 6 of 6 passed,
   with a new test (`freeze_trunk`: only the heads change, and a saved and reloaded training
   state with frozen parameters continues exactly) and the floor rule added to the calibration
   test. Smoke of the runner, twice: one straight run; one interrupted run (TERM to the runner
   while the gate's training run was going on: it stopped at once and left no process; a second
   runner on the same work directory was refused; TERM to `ft_mc_s0` in wave 1; KILL to
   `ft_tdfz_s0` in the chain of wave 2; four invocations in all). Every `train_log.csv`,
   `td_log.csv`, `calib.txt` and snapshot file (85 files) is byte-identical between the two
   runs, and all 95 evaluation CSVs are equal except their timing column. The stage `extend`
   was run once on the straight smoke (rule check, the two extension arms, their evaluations, no
   validation rows).

## 11. How to run

    scripts/run_rlinit.sh

from the repository root, with `build/imitdiag` built (`pm_train`, `pm_imit`). Start the same
command again after an interruption. Stages: `speed gate wave1 wave2 eval report`
(`--stages "..."` runs a subset). Outputs: `results/rlinit/` (small files, tracked) and
`runs/rlinit/` (snapshots, checkpoints, logs; not tracked). `STAMP` holds the budget; `GATE.txt`
the gate; `TABLES.md` the tables and the verdicts by the rules of section 8. `STAMP` also records
the git commit, the number of changed paths in the tree at the start, and the SHA-256 of the two
binaries, the template, the jobs file, the two scripts and the start model (provenance, in case
the run is started from a tree with uncommitted changes).

The extension of section 8 is not in the default stage list. If the rule allows it, start
`scripts/run_rlinit.sh --stages "extend report"` after the run has finished.
