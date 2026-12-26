# Experiment RL-init: RL fine-tuning from the imitation model. Report

This report reads the measured tables (`TABLES.md`) by the rules that were fixed before the run
(`PROTOCOL.md`). It adds no new run.

Where the numbers come from:

* **[T]** copied from `TABLES.md` (the authoritative tables).
* **[C]** computed for this report from the raw files in this directory (`<arm>/td_log.csv`,
  `<arm>/train_log.csv`, `<arm>/run.txt`, `STAMP`) or from the curve tables of `TABLES.md`
  (for example "the first snapshot at which D meets the 'degrades' condition"). The protocol did
  not ask for these; they are descriptions made after the results were seen.
* **[P]** taken from `PROTOCOL.md` (settings and the checks made before the freeze).

All catch rates are against P5 on the 4,800 benchmark episodes of the **24 training maps**,
greedy policy, unless the text says "validation". "Steps" are joint steps with updates, counted
after the warm-up (one update every 4 steps, so 300,000 steps = 75,000 updates). One seed per
arm, two for FT-TD. Standard errors (SE) are over the 24 maps, not over training runs.

The arms [P, section 4]:

| arm | start | target | lr | body |
|---|---|---|---|---|
| FT-TD (seeds 0, 1) | imitation model `wd` turned into a Q-network, calibrated | 3-step Double DQN | 1e-4 | trained |
| FT-MC | same | real return, no bootstrap | 1e-4 | trained |
| FT-OR | same | exact oracle value of the taken joint action | 1e-4 | trained |
| FT-HI | same | 3-step | 3e-4 | trained |
| FT-OR-FZ / FT-TD-FZ / FT-MC-FZ | same | as FT-OR / FT-TD / FT-MC | 1e-4 | frozen; only the value and advantage heads learn |
| SCR | random | 3-step, the E3 recipe | 3e-4 | trained |
| TANDEM | random | 3-step; every action from the frozen imitation model (eps 0.05) | 3e-4 | trained |

## 1. Summary

* **The start was exact.** Gate G0 passed: the start network played all 4,800 benchmark
  episodes exactly as the imitation model (catch 0.921 for both) [T, section 1].
* **Every fine-tuning arm lost the supervised policy.** Final catch (the mean of the last two
  evaluations, as the rule says) is between 0.023 (FT-HI) and 0.522 (FT-TD-FZ), from 0.921.
  Verdict "collapse" for 7 of the 8 fine-tuning arms and "degrades" for FT-TD-FZ [T, section 5].
  The last snapshot alone is between 0.018 and 0.372 [T, section 4].
* **Both FT-TD seeds collapse:** 0.171 and 0.121 [T].
* **Exact targets do not save it.** FT-OR, which learns from the exact oracle values and so has
  no bootstrapping and no sampled-return noise, ends at 0.218 [T]. With the body frozen as well
  (FT-OR-FZ) it ends at 0.250 [T], and its curve swings: 0.682, 0.684, 0.271, 0.526, 0.133,
  0.367 at 50,000 ... 300,000 steps [T].
* **Decision table: rule 1 fires,** with the branch "FT-OR-FZ degrades too": the cause is the
  value representation or the optimisation; even the heads alone move the policy. The rule's
  wording adds "the value error is larger than the action gaps in Q"; the two sizes are
  measured, but why the policy moves is a hypothesis with two parts that work together: the
  value error and the optimiser (Adam), section 4.4. By the rule, the other arms are not read as
  evidence about targets (bootstrapping, credit assignment) [T, section 6].
* **Speed of the loss.** With the body trained, the policy changes at once (only 0.63-0.82 of
  the episodes are still identical to the imitation model's after 200 steps; timeouts always
  count as identical, so a policy that never catches still scores about 0.079) and the catch rate
  is measurably lower by 500-2,000 steps [T; C]. With the body frozen, the catch rate holds for
  10,000-25,000 steps and then breaks [T; C]. The higher learning rate is fastest: FT-HI is at
  0.485 after 2,000 steps and 0.018 at the end [T].
* **From scratch nothing is learned.** SCR (the E3 recipe, same wide network, same budget) ends
  at 0.001; TANDEM (fresh network, all data from the frozen imitation model, 862 captures in its
  last 1,000 training episodes) ends at 0.003. Both are "no learning" by the rule [T].
* **Validation maps:** every arm 0.000-0.043; the imitation model itself 0.062 [T, section 8].

## 2. The question and the answer

**The question** [P, section 1]: if DQN starts from the supervised DAgger model `wd`, does
fine-tuning keep it, improve it or destroy it? And which part of RL is responsible:
exploration, credit assignment under the sparse reward, bootstrapping, or the step size?

**The answer, in this run:**

1. **It destroys it.** Every fine-tuning arm, with every target and both learning rates, ends
   far below the start. Nothing improves.
2. **Which part is responsible: by the fixed rule, the value representation and the
   optimisation, not the targets.** The arm with exact targets (FT-OR) loses as much as the RL
   arms (0.218 against 0.121-0.204 for FT-TD and FT-MC). So bootstrapping and the noise of the
   sampled return are **not needed** for the loss. The arm with exact targets and a frozen body
   (FT-OR-FZ) also loses it. So a changing shared body is not needed either; the two heads alone
   are enough.
3. **What the rule does not say.** Rule 1 says the other arms "are not read as evidence about
   targets". Rules 2-7 were not reached, so this run gives no reading on bootstrapping or credit
   assignment; it does **not** show that they are harmless. That their effect is hidden by the
   larger effect of the value step is a hypothesis. Exploration is not tested either: rule 5,
   the one that reads SCR and TANDEM, is never reached. The fine-tuning arms do not need to
   explore to find the good policy, since they start with it.
4. **The mechanism named by the rule.** "The value error is larger than the action gaps in Q."
   The two sizes are measured. That condition alone does not explain the movement: the
   optimiser (Adam) is the second part. The snapshots show that the frozen body stayed exactly
   unchanged and that the advantage head moved; the step from there to the lost captures is a
   hypothesis (section 4.4).

## 3. The fixed rules and their verdicts

### 3.1 Verdict per arm (mean of the last two evaluations) [T, section 5]

| arm | start | final | D | SE | verdict | objective change (SE) |
|---|---|---|---|---|---|---|
| FT-TD seed 0 | 0.921 | 0.171 | -0.750 | 0.037 | collapse | -0.510 (0.023) |
| FT-TD seed 1 | 0.921 | 0.121 | -0.800 | 0.031 | collapse | -0.540 (0.022) |
| FT-MC | 0.921 | 0.204 | -0.717 | 0.036 | collapse | -0.492 (0.023) |
| FT-OR | 0.921 | 0.218 | -0.703 | 0.032 | collapse | -0.485 (0.022) |
| FT-HI | 0.921 | 0.023 | -0.898 | 0.024 | collapse | -0.601 (0.025) |
| FT-OR-FZ | 0.921 | 0.250 | -0.671 | 0.030 | collapse | -0.463 (0.021) |
| FT-TD-FZ | 0.921 | 0.522 | -0.399 | 0.038 | degrades | -0.292 (0.021) |
| FT-MC-FZ | 0.921 | 0.217 | -0.704 | 0.031 | collapse | -0.486 (0.019) |
| SCR | 0.000 | 0.001 | +0.001 | 0.000 | no change; no learning | +0.000 (0.000) |
| TANDEM | 0.000 | 0.003 | +0.003 | 0.001 | no change; no learning | +0.002 (0.001) |

* **Divergence check (first):** no run stopped with `FAILED_divergence`; all ten have status OK
  and 75,000 updates [T, section 3].
* **Collapse** = degrades and below half the start (0.4605). FT-TD-FZ (0.522) is above half, so
  it is "degrades". Its curve swings (0.417, 0.556, 0.330, 0.672, 0.372 from 100,000 steps on
  [T]); with another pair of last evaluations it could have been "collapse". The verdict is the
  one the rule gives.
* **Seeds:** both FT-TD seeds collapse, so the decision table reads FT-TD as one arm [T].
* **Objective check:** the rule asks whether a lower catch rate comes with a higher discounted
  objective (mean gamma^(T-1)), which would mean "RL follows its discount (speed over
  certainty)". It does not: in every fine-tuning arm the objective falls too, by 0.29-0.60 with
  SE about 0.02 [T]. The caught episodes also get longer, not shorter (mean T 42.1 at the start,
  48.2-54.4 at the end; the exception is FT-HI with 38.7, where only 1.8% of the episodes are
  caught) [T]. So the loss is not a trade of certainty for speed.
* **Transient damage:** does not apply; no final verdict of a fine-tuning arm is "no change" or
  "improves".
* **SCR and TANDEM:** final catch below 0.05 in both, so "no learning" [T].
* **Valid rate** (no verdict, reported): falls from 0.915 to 0.425-0.666 in the fine-tuning arms
  at the last snapshot (0.425 is FT-HI; the others 0.537-0.666) [T].

### 3.2 Decision table (first rule that matches) [T, section 6; P, section 8]

| rule | condition | matches? |
|---|---|---|
| 1 | FT-OR degrades | **yes** (collapse). Branch: FT-OR-FZ degrades too (collapse): "even with the body frozen the heads move the policy; the value error is larger than the action gaps in Q. The other arms are not read as evidence about targets." |
| 2-7 | | not reached (the first match counts) |

For the record, and **not as a reading** (the table stops at rule 1): rule 2 would need FT-OR to
hold; rules 3, 4, 6 and 7 need FT-TD to hold or improve; rule 5 needs all fine-tuning arms to
hold. None of these conditions is true in this run. The sub-rule of rule 1 that reads the three
frozen-body arms against each other ("FT-OR-FZ holds: ... FT-MC-FZ degrades -> credit
assignment ...") applies only if FT-OR-FZ holds. It does not, so the frozen-body arms are not
read as evidence about targets either.

## 4. Reading of the curves

### 4.1 When the policy moves

The "same" column is the fraction of the 4,800 benchmark episodes that are identical to the
imitation model's (same outcome and same length for the same start). It shows whether the greedy
policy changed at all [T, section 4]. Two timeouts (length 100) always count as identical, so a
policy that never catches still scores about 0.079, the imitation model's timeout share: SCR and TANDEM
show exactly 0.079 at every snapshot, and the full-body arms end at 0.084-0.090. Among the
imitation model's caught episodes the identical share is at least (same - 0.079) / 0.921 [C];
for example 0.60-0.80 at 200 steps in the full-body arms, and 0.53-0.59 at 25,000 steps in
FT-OR-FZ and FT-TD-FZ.

| arm | same @ 200 | same @ 1,000 | same @ 10,000 | first snapshot with D <= -0.02 and D <= -2 SE [C] | first snapshot below 0.4605 [C] |
|---|---|---|---|---|---|
| FT-TD s0 | 0.754 | 0.543 | 0.163 | 1,000 | 10,000 |
| FT-TD s1 | 0.737 | 0.529 | 0.167 | 1,000 | 10,000 |
| FT-MC | 0.819 | 0.640 | 0.304 | 2,000 | 100,000 |
| FT-OR | 0.756 | 0.590 | 0.276 | 1,000 | 50,000 |
| FT-HI | 0.634 | 0.333 | 0.106 | 500 | 5,000 |
| FT-OR-FZ | 0.988 | 0.954 | 0.763 | 50,000 | 150,000 |
| FT-TD-FZ | 0.991 | 0.978 | 0.845 | 50,000 | 100,000 |
| FT-MC-FZ | 0.981 | 0.956 | 0.629 | 25,000 | 150,000 |

(FT-OR at 500 steps just misses the condition: D -0.0196, 2 SE 0.0198. FT-HI meets it at 500
steps: D -0.034, SE 0.011.)

* **Body trained:** 18-37% of the episodes already differ after 200 steps (50 updates), and
  the catch rate is measurably lower by 500-2,000 steps. FT-TD drops to 0.796 / 0.771 at 2,000
  and 0.468 / 0.487 at 5,000 steps [T]. FT-MC is the slowest of these (0.894 at 2,000, 0.737 at
  10,000) but ends at the same level [T]. This repeats the pre-freeze check [P, section 10].
* **Body frozen:** the catch rate stays within 0.02 of the start up to 10,000 steps (FT-MC-FZ)
  or 25,000 steps (FT-OR-FZ, FT-TD-FZ) [T]. The policy does change before that: at 25,000 steps
  only 0.57-0.62 of the episodes are identical (FT-OR-FZ, FT-TD-FZ; floor 0.079), but the changes do not
  cost captures yet, and the valid rate is still 0.897-0.903 [T]. Then the catch rate breaks
  (FT-MC-FZ 0.512 at 25,000; FT-OR-FZ 0.682 and FT-TD-FZ 0.819 at 50,000) [T].
* **Frozen-body curves swing; full-body curves fall steadily.** FT-MC-FZ goes 0.512 -> 0.848 ->
  0.566 -> 0.145 from 25,000 to 150,000 steps [T]; FT-OR-FZ and FT-TD-FZ swing by up to about
  0.4 between snapshots (0.14-0.41 after 50,000 steps) [T; C]. The full-body arms fall almost monotonically from 10,000 steps on [T].
* **Step size:** FT-HI (lr 3e-4) is the fastest and the deepest: 0.767 at 1,000, 0.485 at 2,000,
  0.018 at 300,000 steps [T]. Rule 4 (step size) is not reached, so this is a description: a
  three times larger step gives the same loss faster.

### 4.2 Value fit during training [C, from `<arm>/td_log.csv`]

Mean absolute error between the target and the fitted value of the sampled batches (the log's
"TD error"; for the oracle arms it is the error against the exact oracle value), at the given
step:

| arm | 1,000 | 5,000 | 25,000 | 100,000 | 300,000 |
|---|---|---|---|---|---|
| `td0` (FT-TD settings, lr 0; 20,000 steps) | 0.114 | 0.115 | 0.115 (at 20,000) | | |
| FT-TD s0 | 0.090 | 0.060 | 0.064 | 0.057 | 0.031 |
| FT-MC | 0.250 | 0.216 | 0.180 | 0.162 | 0.080 |
| FT-OR | 0.159 | 0.134 | 0.123 | 0.112 | 0.077 |
| FT-HI | 0.085 | 0.062 | 0.063 | 0.041 | 0.004 |
| FT-OR-FZ | 0.164 | 0.152 | 0.135 | 0.169 | 0.260 |
| FT-TD-FZ | 0.094 | 0.071 | 0.065 | 0.068 | 0.060 |
| FT-MC-FZ | 0.258 | 0.262 | 0.276 | 0.317 | 0.220 |
| TANDEM | 0.097 | 0.057 | 0.032 | 0.024 | 0.021 |

* `td0` [T, section 2]: mean signed TD error +0.0027 (not flagged; the limit was +0.02), mean
  absolute 0.1147. The start values agree with the TD targets on average but are wrong by about
  0.11 per sample.
* With the body trained, the error falls quickly (from 0.114 for the start network, `td0`, to
  0.090 after 1,000 and 0.060 after 5,000 steps of FT-TD)
  **while** the policy is being lost. A better value fit does not protect the policy.
* With the body frozen and exact targets (FT-OR-FZ), the error against the exact values stays at
  0.135-0.164 in the first 25,000 steps: the linear value head on the imitation features does
  not fit the values better than this. This is the most direct measurement of the per-sample
  value error in this run.
* Late in the runs the error falls in the full-body arms (FT-HI 0.004) as the fitted values fall
  towards 0 with the catch rate (fitted mean of FT-HI 0.014 at the end, `train_log.csv`) [C]:
  the networks fit the values of a policy that rarely catches.

### 4.3 Captures in training [T, section 3; C, `train_log.csv`]

With the imitation policy at eps 0.05 the ghosts catch P5 in about 875 of 1,000 training
episodes (`td0`, lr 0: 872-879 once the window holds 1,000 episodes [C]; TANDEM: 862 at the end
[T]). At the end the fine-tuning arms catch in 27 (FT-HI) to 528 (FT-TD-FZ) of the last 1,000
training episodes [T]. The training data of the fine-tuning arms changes as the policy gets
worse.

### 4.4 The mechanism: what is measured and what is a hypothesis

Rule 1 names "the value error is larger than the action gaps in Q" as the reading. Split into its
parts:

* **[measured] The action gaps in Q are tiny.** beta = 0.005 / g with the median gap between the
  two largest logits g = 15.84, so beta = 0.00032 and the Q gap of the median warm-up state is
  0.005 by construction [T, section 2; P, section 3].
* **[measured] The per-sample value error is about 20-35 times larger.** Mean absolute TD error of the
  start network 0.115 (`td0`) [T]; error against the exact values with the body frozen
  0.135-0.164 in the first 25,000 steps of FT-OR-FZ [C]; held-out explained variance of the
  calibrated value 0.186 (0.119 for the warm-up of FT-TD seed 1) [T]. (0.115 / 0.005 = 23;
  0.135-0.164 / 0.005 = 27-33.)
* **[measured] The policy moves even when only the heads learn and the targets are exact**
  (FT-OR-FZ) [T].
* **[measured] What moved in the frozen arms** [C, read from the raw tensors of the snapshots
  in `runs/rlinit/<arm>/snap_*.pt` against `snap_init.pt`; this run's files, no new training]:
  * The freeze was exact: `conv1`, `conv2` and `fc` are bit-for-bit unchanged in every snapshot
    of FT-OR-FZ, FT-TD-FZ and FT-MC-FZ. beta is fixed in the code and the same in all arms.
  * The advantage head was not still. Relative change (Frobenius norm) of its weight matrix
    at 300,000 steps: FT-OR-FZ 0.36, FT-TD-FZ 0.34, FT-MC-FZ 0.73, against 0.29 (FT-OR) and
    0.27 (FT-TD) in the full-body arms. The mean absolute change per weight in FT-OR-FZ is
    0.006 / 0.028 / 0.076 after 2,500 / 12,500 / 75,000 updates. That is of the size that Adam
    steps of about `lr` = 1e-4 allow (steps of random sign would give about 0.03 after 75,000
    updates, steps of one sign 7.5), so the drift is limited by the learning rate and has a
    directed part.
  * The advantage biases change sign between snapshots. FT-OR-FZ, action 0: -0.32 at 200,000
    steps, +0.07 at 300,000. FT-MC-FZ, actions 2 / 3: +0.18 / -0.12 at 200,000 and -0.62 / +0.61
    at 300,000 steps. The catch rate swings at the same time (FT-OR-FZ 0.526 at 200,000, 0.133
    at 250,000, 0.367 at 300,000). The median logit gap is 15.8, so bias shifts of this size
    flip only states with small gaps.
  * With the body trained, the body moves much more (largest change of one `fc` weight 1.44 in
    FT-OR, 1.08 in FT-TD).
* **[hypothesis] The causal step: two parts that work together.** In `Q = V + beta * (A - max A)`
  the advantage head gets a gradient only from samples with a non-greedy action (for the greedy
  action the gradient to A cancels), and that gradient is scaled by beta.
  (i) On such a sample the value residual (about 0.1) is about 100-300 times beta times the
  logit difference (mean about 1.4 logits on the warm-up rows, so about 0.0005). So the sign of
  the update of A is set by the value error, not by how good the action is; roughly half of the
  updates push a non-greedy action up.
  (ii) Adam normalises every parameter's step to about `lr`, whatever beta is [P, section 9]. A
  gradient scaled by beta still gives a full-size step. With plain gradient descent the step
  would be about lr * beta * 0.1, below 1e-9, and A would in effect not move.
  Neither part alone moves the policy; the frozen-body arms cannot tell them apart. Over thousands
  of updates this can reorder actions: quickly through the shared body (full-body arms), more
  slowly through the advantage head alone (frozen arms). The swings of the frozen arms would
  then come from the advantage drift changing direction as the replay data follow the changing
  policy, while the full-body arms fall steadily because the body drift is larger and keeps its
  direction. This fits the timing (section 4.1), and the arm with the largest error, FT-MC-FZ
  (about 0.26), breaks first among the frozen arms. Still not measured: which states flip their
  greedy action, and whether the flips follow the sign of the value error (section 9, point 2).
  A cheap test that separates (i) from (ii): FT-OR-FZ with plain gradient descent, or with a
  separate optimiser for the advantage head whose learning rate is scaled by beta.

### 4.5 SCR and TANDEM

* **SCR** ends at 0.001; its training episodes catch P5 0-1 times in 1,000 [T; C]. The earlier
  1M-step runs from scratch reached about 0.02 [P, section 9]; this run has 300,000 steps with
  the wide network.
* **TANDEM** is trained on data in which the ghosts catch P5 in 862 of 1,000 episodes [T]. It
  fits the values along that data well (absolute TD error 0.021 at the end, fitted mean 0.76
  [C]), yet its greedy policy catches 0.003 [T]. So DQN did not turn expert-generated data into a
  working greedy policy in this setting.
* **Which explanation is supported?** Two explanations fit this: (a) the known offline-RL
  problem: the data hold almost only the expert's actions (eps 0.05 per ghost), so the values of
  the other actions are hardly ever corrected, and the greedy choice among them is close to
  arbitrary (the protocol names this coverage caveat, section 9); (b) the value-representation
  problem of rule 1: the value differences between actions are small against the remaining
  errors. **This run does not separate them.** TANDEM has no oracle-target or frozen-body twin,
  and the rule that would read it (rule 5) is not reached. Both stay hypotheses.
* **[C] One observation supports (a).** TANDEM's data come from the same behaviour as the
  FT warm-up (the imitation model at eps 0.05). For that behaviour the real discounted return per
  row is 0.590 (`gate_calib.txt`, mean_G), and the calibrated start network agrees on average
  (fitted mean 0.584, mean signed TD error +0.003, `td0`). TANDEM's Q of the taken actions has a
  mean of 0.79 at 50,000, 0.76 at 100,000 and 0.763 at 305,000 joint steps, while its mean
  signed TD error at the end is 0.00003 and its absolute error 0.021 (`tandem_s0/train_log.csv`,
  `td_log.csv`). So its values agree with their own targets but sit about 0.17-0.20 above the
  real returns of the same behaviour. That is the usual sign of bootstrapping through actions
  the data do not contain. Caveat: the replay window (100,000 rows) and the calibration rows
  (40,000) are different samples of the same policy. This does not exclude (b). No wiring error
  was found: the behaviour policy chooses every ghost action, captures are logged with a
  positive reward, and the mean combine is the default forward.

## 5. Per map family [T, section 7]

Final catch, mean of the 4 maps of each family:

| arm | maze_b | maze_nb | open_b | open_nb | rooms_b | rooms_nb |
|---|---|---|---|---|---|---|
| REF | 0.804 | 0.799 | 0.971 | 0.988 | 0.992 | 0.973 |
| FT-TD s0 | 0.030 | 0.008 | 0.089 | 0.276 | 0.417 | 0.206 |
| FT-TD s1 | 0.007 | 0.006 | 0.061 | 0.225 | 0.256 | 0.172 |
| FT-MC | 0.069 | 0.056 | 0.120 | 0.299 | 0.428 | 0.250 |
| FT-OR | 0.123 | 0.060 | 0.129 | 0.241 | 0.488 | 0.267 |
| FT-HI | 0.003 | 0.001 | 0.021 | 0.054 | 0.053 | 0.009 |
| FT-OR-FZ | 0.141 | 0.127 | 0.134 | 0.356 | 0.467 | 0.276 |
| FT-TD-FZ | 0.333 | 0.316 | 0.439 | 0.719 | 0.701 | 0.626 |
| FT-MC-FZ | 0.058 | 0.053 | 0.122 | 0.377 | 0.480 | 0.211 |
| SCR | 0.002 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| TANDEM | 0.005 | 0.003 | 0.005 | 0.001 | 0.000 | 0.003 |

* The loss is in every family. **Mazes lose almost everything** (0.001-0.141 in all fine-tuning
  arms except FT-TD-FZ, from 0.80) [T]. Rooms with borders keep the most (0.26-0.49 in the
  full-body arms other than FT-HI) [T].
* Borderless open maps keep more than open maps with borders in every fine-tuning arm (for
  example FT-TD s0 0.276 against 0.089) [T]. Not asked by the protocol, one seed: a description.
* Rule 6 (report by family when FT-TD improves) is not reached; this section is descriptive.

## 6. Validation maps (one evaluation, descriptive) [T, section 8]

| policy | catch | valid |
|---|---|---|
| REF (imitation model) | 0.062 | 0.536 |
| FT-TD s0 / s1 | 0.003 / 0.000 | 0.480 / 0.482 |
| FT-MC | 0.012 | 0.478 |
| FT-OR | 0.021 | 0.501 |
| FT-HI | 0.001 | 0.417 |
| FT-OR-FZ / FT-TD-FZ / FT-MC-FZ | 0.028 / 0.043 / 0.013 | 0.516 / 0.521 / 0.500 |
| SCR | 0.000 | 0.410 |
| TANDEM | 0.002 | 0.429 |

Every policy is near 0 on unseen maps, the imitation model included (0.062, the same value as in
experiment M1). Fine-tuning does not help there either; every arm is below REF. No decision read
these numbers. The 18 test maps were not read.

## 7. Limits

* **One seed per arm** (two for FT-TD). Standard errors are over maps. "Collapse" means "in this
  run". The two FT-TD seeds agree (0.171, 0.121), which makes a lucky seed an unlikely
  explanation for the main arm, but this is no test for the other arms.
* **VDN only**, no independent or shared-DQN fine-tuning arm (flag F2) [P].
* **The start is policy-exact but not stable** [P, section 9]. The value head is linear on
  features that were trained for imitation and ignore the time feature; it explains only
  0.12-0.19 of the variance on held-out episodes [T]. Another initialisation (for example a value
  network fitted to the oracle values first, or a separate value network) could behave
  differently. The result is about **this** conversion of a logit network into a Q-network: max
  combine, a small fixed beta, Adam.
* **beta was fixed by rule** (0.005 / g). A larger beta gives larger Q gaps; it was not tried.
  The least-squares beta was noise (-0.00012 and +0.00065 on the two warm-ups) [T].
* **The causal step of section 4.4 is a hypothesis.**
* **The calibrated values are those of the eps 0.05 policy, not of the greedy policy** [P].
* **The oracle value of FT-OR is a lower bound** of the best value against P5, because P5 breaks
  ties at random; so its targets differ a little from the calibrated values at step 0 [P].
* **Flags:** F1 (wide network below 8 steps per second) did not apply (44.95). F3: no new model
  file is committed; `SHA256SUMS` (142 lines) and the `calib.txt` files are kept in this
  directory, the snapshots stay in `runs/rlinit/` [P].
* **SCR and TANDEM** differ from the fine-tuning arms in the start, the eps schedule, the learning
  rate (3e-4) and the combine (mean) [P]. TANDEM's failure can also be a coverage problem [P].
* **300,000 steps** is short for SCR; for the fine-tuning arms it is long enough to see the loss.
* **The frozen-body curves swing,** so their verdicts depend on which two snapshots are last.
* **The reward discounts and the catch rate does not;** the objective check rules out the "speed
  over certainty" reading here.
* VDN cannot represent optimal sets that are not products of per-ghost sets (2.37% of states)
  [P]; this is far too small to explain a fall from 0.92 to about 0.2.
* Training maps only. The TD-error, "first snapshot" and family comments of this report were
  made after the results were seen.

## 8. Deviations from the protocol

No rule, arm, seed, setting or reading was changed. The differences are in the conduct of the
run:

* **No interruption.** One runner invocation (`runner_invocations.txt`), `resumes=0` and
  `status=OK` in all twelve `run.txt` files (ten arms, `gate`, `td0`) [C]. No divergence.
* **Speed.** The budget stage measured 44.95-45.70 steps per second (slowest 44.95), lower than
  the 51.5-52.2 measured before the freeze. The rule still gave N = 300,000 for all arms
  [T; `STAMP`].
* **Time.** The run took 581 minutes (`runs/rlinit/logs/run_main.log`, not in the repository)
  against about 6.4 h estimated, inside the 12-hour budget. Wave 1 took 2 h 48 min instead of
  1.7 h, because SCR ran at 30.1 steps per second (10,067 s); this added about 1 h [T; C,
  `scr_s0/run.txt`]. Wave 2 took 5 h 38 min instead of 2.1 h. Its training runs ended at 03:54,
  2 h 17 min after the start of the wave against 1.7 h planned (TANDEM 37.0 steps per second,
  8,209 s), so TANDEM's own delay was small. The main cause is a difference in conduct: the
  runner (`run_rlinit.sh`, the `curve2` jobs) ran **every** training-map evaluation of the
  wave 1 and wave 2 arms inside wave 2, and waited for all of them, not only until the chain of
  frozen-body arms ended (about 04:09) as PROTOCOL section 6 plans ("about 17 of 98"). These
  evaluations took 3 h 22 min (03:54 to 07:16). The eval stage then took 62 minutes instead of
  2.4 h, because most evaluations had already been done. In total the evaluations took about
  4.4 h, well above the plan [C, log times]. The order of the evaluations does not change any
  number. Nothing was changed because of the timing.
* **Extension.** The stage `extend` is not in the default stage list and was not started, so
  there is no `EXTENSION.txt`. The rule, computed here [C]: the budget ends 12 h after the
  `STAMP` date (2026-11-14 22:39:35 UTC), at 10:39:35; the run ended at 08:18:05, leaving
  8,490 s. The rule needs more than N / speed_min + 1 h = 300,000 / 44.95 + 3,600 = 10,274 s.
  So the extension was **not due**, and not running it agrees with the rule. The check was made
  by hand for this report, not by the stage as the protocol describes.
* **Uncommitted path at the start.** `STAMP` records `git_changed_paths=1`. Which path it was
  is not known. It was not `results/rlinit/runner_invocations.txt`: the runner reads the head
  and the changed paths together after the speed stage, and the recorded head `97bb1aa` (the
  commit "run started", made during the speed stage) already holds that file with its present
  content [C]. All `run.txt` files have the same source digest and `build_matches_source=yes`,
  and `STAMP` holds the hashes of the binaries, configs, scripts and start model, which are the
  same everywhere.
* **Commit lines.** The runs record four different `git_commit` values: `b4a20b9` for the four
  speed runs (they started before the "run started" commit), and `97bb1aa`, `fe3cc88`,
  `58506e7` for the others, because interim outputs were committed during the run. The source
  digest is the same in all 16 `run.txt` files [C].
* **Validation maps** were evaluated once, as planned; the 18 test maps were not read.
* **Additions in this report** that the protocol did not ask for: the TD-error table, the "first
  snapshot" columns, the training-capture reading, the family comments, the reading of the
  snapshot weights (section 4.4) and the TANDEM value comparison (section 4.5). Marked [C].

## 9. What follows (proposal; nothing here is done or decided)

1. **The answer to the milestone question is "DQN fine-tuning destroys the supervised policy",
   and the controls point at the Q-value regression step:** a per-sample value error of about
   0.1 against action gaps of about 0.005, together with an optimiser (Adam) that gives the
   advantage head full-size steps although its gradient is scaled by beta. Both the value
   representation and the optimiser are candidate causes (section 4.4). Methods that keep the
   policy explicit, or that force the expert's action gap, address the first. Candidates for a
   new protocol:
   * **Actor-critic or policy-gradient fine-tuning with an anchor to `wd`.** The imitation
     network stays the policy (its logits are policy logits); a KL penalty or a
     behaviour-cloning loss keeps it close to `wd`; a critic only supplies the advantage signal.
     The critic's errors then move the policy only through the policy-gradient step, whose size
     the anchor limits.
   * **A separate value network** that does not share the policy body, so fitting the value
     cannot move the policy features. The frozen-body arms show that this alone is not enough
     while an advantage head still learns from value errors, so it belongs with one of the other
     points.
   * **DQfD-style large-margin loss.** Keep the Q form, but add a loss that holds Q(expert
     action) above every other action by a margin (for example 0.05), so the action gap is set
     by the margin and not by beta.
   * **Advantage-weighted regression (AWR / AWAC).** A supervised update of the policy weighted
     by exp(advantage / temperature); with exact oracle data available it stays close to
     imitation.

   A cheap first check for any of these: in the FT-OR setting (exact targets) the method must
   hold the policy for 300,000 steps before an RL target is tried.
2. **Test the mechanism without new training** (cheap). Read the snapshots in `runs/rlinit/` and
   measure, per snapshot, the distribution of the logit gap, how many states changed their
   argmax, and whether the changes follow the sign of the value error on non-greedy actions.
   The weight reading of section 4.4 (frozen body exact, advantage head drifting) is a first
   part of this; the state-level reading is still open.
3. **Separate the two parts of the mechanism** (cheap, one short run): FT-OR-FZ with plain
   gradient descent instead of Adam, or with a separate optimiser for the advantage head whose
   learning rate is scaled by beta. If the policy then holds, the optimiser is a necessary part
   of the loss.
4. **Separate the two TANDEM explanations** (optional): TANDEM with exact oracle targets for all
   actions of the stored states (the tables give them), against TANDEM with targets for the
   taken action only.
5. **GNN, QMIX, PPO.** The earlier decision (research log, entry 21) was that RL initialisation
   from the imitation model, and unseen maps as their own experiment, come before any choice
   between graph networks, QMIX or PPO. The first part is now done. Its result bears on the
   choice: QMIX is another value-decomposition method on the same Q-learning step, so by itself
   it is not expected to fix a value-error-against-action-gap problem [hypothesis]; PPO keeps the
   policy explicit and can be anchored to `wd` (point 1); a graph network is about representing
   the layout, which is the unseen-maps question, not this one. The unseen-maps experiment is
   still open.
