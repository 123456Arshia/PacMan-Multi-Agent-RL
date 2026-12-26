# Experiment M1: near-oracle imitation on the 24 training maps. Protocol (pre-registration)

Written before the run. Section 9 lists what was run before this file was frozen (unit tests,
timing measurements, a pipeline smoke on 2 training maps into scratch directories).

## 0. Question and background

The imitation diagnostics (`results/imitdiag/REPORT.md`, one seed) found on a 4-map subset:

* a network that fits the labelled states exactly is still far from the oracle in its own
  episodes (catch rate vs P5 0.51-0.66);
* with 4 DAgger rounds a wide network with the per-ghost head reached a catch rate of 0.943 and
  a valid rate of 0.947 in its own episodes.

Not known after the diagnostics:

1. whether this works on all 24 training maps (there only the existing 88k network was tried:
   0.619);
2. whether the gain comes from the DAgger states or from the extra training (the control with
   the same extra training and no DAgger states was not run);
3. whether the existing 88k network can fit the 24 maps when it is trained long.

**Goal of M1.** A model that behaves near the oracle on the 24 **training** maps, obtained by
supervised learning, with the controls that answer 2 and 3. The model is meant as a starting
point for RL later. M1 says nothing about unseen maps.

**Hard rules.**

* The 18 test maps are not read by anything here.
* The 6 validation maps are used in two ways only: (a) the monitoring column of `pm_imit train`
  during the two base trainings, as in the earlier experiments; (b) **one** final evaluation of
  the final model of every arm. No decision of this protocol reads a validation number.
* Labels `T_p5` (`results/imit/LABELS`), H = 100, observation `ego+dist`, per-ghost head
  (`head=shared`, the layout RL uses), seed 0. The tables and labelled state sets of the
  imitation experiment are reused read-only.
* One seed per arm. No arm, seed or setting is added after the results are seen, except the
  extension of section 5, by its fixed rule.

## 1. Arms

Trained states: the 345,127 states with held-out flag 0 of the 24 training maps (1,349 gradient
steps per epoch at batch 256). Adam, batch 256, in every arm.

| arm | network | starts from | training | threads |
|---|---|---|---|---|
| **W0** | wide: channels x4, FC 256 (`width=4 fc=256`), 1.39M parameters | random init | 60 epochs on the trained states, lr cosine 1e-3 -> 1e-4 (80,940 steps) | 3 |
| **WD** | wide | W0, last epoch | DAgger, 6 rounds (section 2) | 2 |
| **WC** | wide | W0, last epoch | control of WD: the same number of gradient steps with the same learning rates, on the trained states only (section 3) | 2 |
| **B200** | existing: 88k parameters | random init | 200 epochs on the trained states, lr cosine 1e-3 -> 3e-4 (269,800 steps) | 1 |
| **BD** | existing | B200, last epoch | DAgger, 6 rounds, the settings of WD | 1 |
| **BC** | existing | B200, last epoch | control of BD | 1 |

Why these choices:

* **W0, 60 epochs.** On 4 maps the same network reached a valid rate of 0.99 on the trained
  states after 15-20 of its 60 epochs and 1.000 at the end. With 24 maps there are 6 times more
  states for the same network, so the full 60 epochs are kept (each state is seen 60 times, and
  the run has 6 times the gradient steps of the 4-map run). Fewer epochs would save at most an
  hour.
* **B200** uses the settings of the arm `base200` of the diagnostics (which fitted 4 maps) on 24
  maps. It answers "can the 88k network fit 24 maps when trained long".
* **WD** uses the DAgger settings of the best run of the diagnostics (8 epochs per round, lr
  5e-4 -> 1e-4), with two changes. (1) 50 fresh starts per map and round, not 100: with 24 maps
  this already gives about 1,200 episodes and 60,000-95,000 new states per round, and 100 would
  not fit the time budget. (2) 6 rounds, not 4: on 4 maps the catch rate was still rising by
  0.07 in round 4, and the budget allows 6. See also the extension rule.
* **WC** is the control that was missing. It is matched in gradient steps, not in epochs: a
  DAgger round trains on more states than the control has, so "the same epochs" would give the
  control 20-50% fewer steps.
* **BD / BC** are cheap (about 2 hours on one core each) and separate network size from the
  method: the diagnostics compared a wide network on 4 maps with the existing one on 24.
* The centralized head, other observations and other architectures are not run: the diagnostics
  found no consistent difference, and RL uses the per-ghost layout.

The final model of an arm is its **last** model (last epoch / last round). There is no model
selection: `best.pt` of the base trainings is written by the tool and not used.

## 2. DAgger (WD, BD)

`pm_imit dagger` with `resume=1 exclude_heldout=1`.

* **Round 0** is the base model (W0 or B200); it is only evaluated.
* **Rounds 1-6.** The current model plays greedily against P5 from 50 fresh protocol-R starts
  per map (streams `imitdiag-dagger-start-<map>` / `-env-<map>`, seed, round; a start is redrawn
  while it or its slot-swapped twin is a benchmark start or has no forced capture). No mixing
  with the oracle. Every visited state with finite T is labelled with `A*(s)` from the tables and
  added to the DAgger data, duplicates included, **except the excluded states below**. Then 8
  epochs on the trained states plus all DAgger states so far, lr cosine 5e-4 -> 1e-4 within the
  round. The Adam state starts fresh in round 1 (a model file does not store it) and is kept
  from then on.
* **Held-out states stay held out (fix of a finding of the diagnostics).** In the diagnostics a
  few percent of the "novel held-out" states were visited by the collection and trained on. Now a
  visited state is **not added** if its position (Pac-Man cell and the two ghost cells in any
  order) is the position of a novel held-out state (flag 1) of the map's labelled state set, or
  of one of its 200 benchmark starts. The episode goes on as usual. The tool counts these states
  per round (`skipped_heldout`, `skipped_bench`). So the valid rate on the novel held-out states
  is a rate on states that were never trained on, in every round, with no separate replay. Cost:
  the DAgger data has small holes (about 1-3% of the visited states in the diagnostics). This can
  only make the task harder, not easier.
* **After every round** (also round 0), with that round's model: valid rate on all 345,127 trained
  states, on the 30,257 novel held-out states and on all DAgger states so far; catch rate and
  valid rate in its own episodes on the first 100 benchmark starts of each map vs P5 (2,400
  episodes). The collection episodes of a round (previous model, fresh starts) are logged too.

## 3. Controls (WC, BC)

`pm_imit dagger` with `control_of=<directory of the DAgger run>`. The control starts from the same
base model, collects nothing, and in round r trains on the **trained states only** for exactly
the number of gradient steps its DAgger run made in round r: 8 chunks of
ceil((345,127 + DAgger states of the reference after its collection of round r) / 256) steps,
chunk e with the learning rate of the reference's epoch e. The passes over the trained states go
on across chunks and rounds (a new shuffle per pass). Adam starts fresh in round 1, as in the
DAgger run. After every round the control is evaluated like the DAgger run.

The control reads the reference's state count from its `dagger_states.txt`, which is written
right after the collection. So the control runs next to its DAgger run and is behind it only by
the collection time.

What differs between a DAgger run and its control: the DAgger states, and nothing else that was
controlled for (same start model, same steps, same learning rates, same batch size but for the
last batch of an epoch or pass).

## 4. Metrics and definitions

All on the 24 training maps unless stated.

* **Valid rate on a state set**: share of the states where the greedy joint action is in
  `A*(s)`, pooled over all states of the set (not the mean of the on-trajectory and the uniform
  rate). Sets: trained (345,127), novel held-out (30,257), DAgger states.
* **Final evaluation** of an arm's last model: all 200 benchmark starts of every map vs P5,
  greedy (4,800 episodes; the per-round benchmark uses the first 100 of them).
  * **Catch rate**: mean over the 24 maps of the map's catch rate.
  * **Valid rate in own episodes** (on-policy valid): over all decisions the model makes in
    states with finite T in these episodes, the share whose joint action is in `A*(s)`.
  * Also reported: the lowest map, the number of maps with a catch rate of at least 0.90, the
    per-map table.
* **Near-oracle** (fixed, the thresholds of the earlier experiments): in the final evaluation
  **valid rate in own episodes >= 0.95 and catch rate vs P5 >= 0.90**. The oracle itself catches
  from every one of these starts. The verdict is given for every arm; the goal of M1 is the
  verdict of WD.
* **Fits**: valid rate on all trained states >= 0.99 (final evaluation).
* **Differences between two arms**: mean over the 24 maps of the per-map difference in catch
  rate, with its standard error over the maps (maps as units). "More than 2 standard errors" is
  reported as a description. With one seed it is not a test of the method.

## 5. Reading rules (fixed now)

**R1. Does the wide network fit 24 maps?** W0 fits (>= 0.99) or not. WD and WC run in both cases.

**R2. Can the existing network fit 24 maps?**

| B200, valid on trained states | reading |
|---|---|
| >= 0.99 | the 88k network can fit 24 maps; the 0.93 of the registered run was training length |
| < 0.99 and the train loss fell by more than 5% over the last 20 epochs | not converged after 200 epochs; capacity not decided |
| < 0.99 and the train loss fell by 5% or less | at 200 epochs the 88k network does not fit 24 maps: a limit of its size (for this optimiser and schedule) |

**R3. Is the goal reached?** WD near-oracle in the final evaluation: yes or no. If yes, `wd/last.pt`
is the model proposed as the starting point for RL. If no, the tables say how far it is, and the
extension rule below applies. A model of an earlier round is never picked.

**R4. DAgger states or extra training?** From the final evaluation:

| outcome | reading |
|---|---|
| WC is near-oracle | the extra training on the original states is enough; DAgger is not needed for the goal |
| WD - WC > 2 standard errors and WC is not near-oracle | the DAgger states cause the gain (for this seed) |
| otherwise | not separated |

The same table is read for BD and BC. WC - W0 is reported as the effect of the extra training
alone.

**R5. Network size.** WD against BD and W0 against B200 are reported side by side. They differ in
the network and in the base training (60 against 200 epochs), so the reading is descriptive.

**Extension (one time, fixed rule).** After round 6 of WD, on its per-round benchmark (training
maps, 100 starts per map; no validation number): if the thresholds are **not** reached there
(catch < 0.90 or valid in own episodes < 0.95) **and** the catch rate rose by at least 0.02 in
round 6, then WD and WC go on to 9 rounds with the same settings, before the final evaluation.
The tool continues a finished run; the result is the same as a run that had 9 rounds from the
start (tested). The runner writes the decision to `EXTENSION.txt` and stops; the extension is a
second start (`--extend`, about 4.5 hours more) and is outside the 12-hour budget. If the owner
does not start it, the report says "extension rule applied, not run". BD and BC are not extended.
The final evaluation, and so the one evaluation on the validation maps, is made once, after the
extension question is settled.

The first `--extend` start writes `extension_run=yes` to `EXTENSION.txt`. From then on WD and WC
are 9-round runs: every later start needs `--extend` (a start without it is refused), also when
the interruption comes during the final evaluation. The tool refuses to cut a run back to fewer
rounds than its checkpoint holds. The final evaluation is refused unless WD and WC are both
finished with the same number of rounds (both 6, or both 9), so the two are never compared at
different rounds. `--extend` is refused if a final evaluation without the extension has already
written files.

**Validation maps.** Descriptive only: state valid rates and the catch rate of every arm's last
model. The diagnostics found that DAgger on the training maps does not help on new maps; no
change there is the expected result.

## 6. Interruptions and resume

The machine can restart at any time. Every long job is resumable:

* `pm_imit train resume=1` writes a checkpoint (model, Adam state, epoch, best epoch) after
  every epoch. `pm_imit dagger resume=1` writes one after every epoch and every round, and the
  DAgger states after every collection. Files are written to a temporary name and renamed.
* A job started again with the same keys goes on after its last finished epoch. All random draws
  are keyed by seed and epoch / round / pass, not by a running generator. The resumed run gives
  the **same** log rows, benchmark rows, DAgger states and model parameters as an uninterrupted
  run. Tested (`tests/test_rl_imitm1.cpp`): training killed repeatedly, and once between a log
  row and its checkpoint; DAgger killed once at each of the 14 stop points of a short run, and
  killed repeatedly; the control killed repeatedly; both networks.
* A DAgger run can be continued with more rounds, never cut back: `rounds` below what the
  checkpoint already holds is refused (tested).
* What is **not** the same after a resume: the wall-clock columns (`seconds`, `wall_seconds`), and
  the `git_commit` line if interim results are committed during the run. Every `train.txt` /
  `dagger.txt` has a line `resumes=N`: the number of starts that found a checkpoint (the
  extension counts as one). A start is recorded at once, in `resumes.log` of the job's
  directory, so a start that is killed before its next checkpoint is counted too.
  `wall_seconds` leaves out the work a killed start did after its last checkpoint.
  `runner_invocations.txt` lists every start of the runner. The report shows the resumes per arm.
* **Machine restarts.** A checkpoint, the DAgger states and the two "finished" files are synced
  to disk (fsync) before they are renamed into place, and the log rows and round models a
  checkpoint relies on are synced before it. The checkpoint before the last one is kept
  (`ckpt.prev.pt`). If a checkpoint cannot be read, the job goes on from the one before it (the
  logs are cut back to match) and the result is still the same; `train.txt` / `dagger.txt` then
  have a line `checkpoint_fallbacks=K`. Tested with a checkpoint cut to zero bytes; a real loss
  of unsynced data was not simulated.
* **One runner at a time.** The runner holds a lock on its work directory, and its jobs hold it
  too. A second start is refused while the first runner or any job it left behind is alive, so
  two processes never write to one job directory. A runner that is stopped by a signal (TERM,
  INT, HUP) stops its jobs. After `kill -9` of the runner alone the jobs go on to the end of
  their chain; a new start is possible when they are gone.
* **Threads.** The unit tests resume inside one process. With real `kill -9` and a new process,
  1 thread gave the same model in 40 of 40 resumes. With 2 threads, 8 of 70 resumes gave a model
  that differed in the last digits (the loaded parameters and Adam state were equal; the
  difference appeared in the first epoch after the resume and then grew to the fourth decimal of
  the rates). The cause inside LibTorch was not found. A resumed job now makes one forward and
  backward pass whose gradient is thrown away before its first step (`imit_warm_up`); with it, 40
  of 40 resumes with 2 threads and 40 of 40 with 3 threads gave exactly the model of the
  uninterrupted run. So identity after a resume is tested, not proven, for the jobs with more
  than one thread (W0, WD, WC). If the run is interrupted, `resumes=N` says which arms are
  concerned.
* A checkpoint refuses another configuration (also another thread count), because the results
  depend on the number of threads.
* A resume loses at most the epoch in progress (up to about 8 minutes for the wide network) and
  2-3 minutes to load the tables again.

## 7. Order, cores and time

`scripts/run_imitm1.sh` (4 cores). Stage `train` runs two chains at the same time:

* wide chain: W0 (3 threads), then WD and WC together (2 threads each);
* existing chain: B200, then BD, then BC (1 thread each, one after the other).

The thread plan follows the timing of section 9, measured on this machine with the jobs running
next to each other as in the plan. The wide network trains 2,070 samples per second with 3
threads next to a 1-thread job, 1,640 with 2 threads when two such jobs and a 1-thread job run
(5 threads on 4 cores), and only 920 with 1 thread. The existing network trains 5,400-5,800 with
1 thread next to the wide jobs. So the wide jobs, which decide the total time, get 2 threads, and
the existing chain runs on what is left. WD and WC start when W0 is done (about 2.8 h). The
existing chain (B200, then BD, then BC) runs next to them until about 7.7 h, so for most of the
WD / WC time there are 5 threads on 4 cores. The 1,640 samples per second of WD and WC were
measured in exactly this state, but only for about 15 seconds. The first real epoch of WD
(round 1) is the check: about 4.1-4.5 minutes are expected (lines `dagger round 1 epoch 1/8` in
`runs/imitm1/logs/wd.log`). If it is much slower, the times below grow by the same factor;
nothing else changes.

| arm | samples to train | speed (samples / s) | training | evaluation, collection | wall time | finishes at about |
|---|---|---|---|---|---|---|
| W0 | 60 x 345k = 20.7M | 2,070 | 2.8 h | 0.05 h | **2.8 h** | 2.8 h |
| WD | 8 x sum over 6 rounds of (345k + DAgger states) = 27-32M | 1,640 | 4.6-5.5 h | 7 x 7 min = 0.8 h | **5.4-6.3 h** | 8.2-9.1 h |
| WC | the steps of WD | 1,640 | 4.6-5.5 h | 7 x 5 min = 0.6 h | **5.2-6.1 h**, behind WD by the collections | 8.4-9.3 h |
| B200 | 200 x 345k = 69M | 5,400-5,800 | 3.3-3.6 h | 0.05 h | **3.3-3.6 h** | 3.6 h |
| BD | 27-32M | 5,400 | 1.4-1.7 h | 0.4 h | **1.8-2.1 h** | 5.7 h |
| BC | the steps of BD | 5,400 | 1.4-1.7 h | 0.3 h | **1.7-2.0 h** | 7.7 h |
| final evaluation | 6 models, 6,000 episodes each | | | | **0.3 h** | 8.7-9.6 h |

**Total: about 9-9.5 hours** of the 12-hour budget, without interruptions. The range comes from
the number of DAgger states per round, which is not known in advance (assumed 60,000-95,000). If
the run threatens to pass 12 hours, nothing is cut by hand: the run is resumable and goes on.
The extension, if the rule asks for it: 3 more rounds of WD and WC, about 4.5 hours.

Memory: a DAgger process holds the tables of the 24 maps, 1.1-1.2 GB (measured: 1.06 GB with the
existing network, 1.22 GB with the wide one). The peak is three such processes during training
(about 3.6 GB) or four evaluation processes at the end (about 4.5 GB), of 15 GB. Disk: under
1 GB (per wide arm: two checkpoints of 17 MB, 7-10 round models of 6 MB, the DAgger states
below 20 MB).

Stages after `train`: `decide` (the extension rule), `eval` (final evaluation, 4 processes with
one thread), `report` (`scripts/imitm1_report.py` -> `TABLES.md`).

Outputs: `results/imitm1/<arm>/` (`train_log.csv`, `train.txt`, `dagger_log.csv`,
`dagger_bench.csv`, `dagger.txt`), `results/imitm1/final/<arm>.<train|val>.<states|episodes>.csv`,
`EXTENSION.txt`, `runner_invocations.txt`, `TABLES.md`. Models, checkpoints and logs are under
`runs/imitm1/` (not in the repository).

```bash
cmake -S . -B build/imitdiag -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/libtorch
ninja -C build/imitdiag pm_imit
scripts/run_imitm1.sh          # with --tables / --data if the imitation run lives elsewhere
# after an interruption: the same command again (with --extend once the extension was started)
```

## 8. Known limits (stated in advance)

* One seed per arm. A difference between two arms is a description of this seed.
* Training maps only. Near-oracle here means "on the maps it was trained on".
* The benchmark starts are also used after every round, as monitoring and for the extension
  rule. They are never DAgger starts and never DAgger states, but the number of rounds can
  depend on them (extension rule). The final catch rate is therefore slightly optimistic if the
  extension is used.
* 13 of the 4,800 benchmark start positions (0.27%) are also positions of trained states (11 of
  uniform states, 2 of trajectory states; the data set of the imitation experiment excludes the
  benchmark starts only as trajectory starts). This is the same in all six arms, the controls
  included.
* **WD gets a smaller DAgger dose per map than the 4-map run it repeats.** The 4-map run had
  4 rounds x 100 starts = 400 collection episodes per map and 22,900 DAgger states per map (1.6
  times its original states). WD has 6 x 50 = 300 episodes per map and, at 60,000-95,000 states
  per round, 15,000-24,000 DAgger states per map (1.0-1.65 times the original states). Only the
  extension (9 rounds, 450 episodes per map) passes the 4-map dose. So if WD misses the
  thresholds, R3 cannot say whether 24 maps are harder or the dose was too small.
* The control is matched in gradient steps, so it sees every trained state more often than
  its DAgger run does (for WC about 80-95 passes over the trained states in the 6 rounds,
  against 48).
* W0 and B200 differ in epochs (60 / 200) and final learning rate (1e-4 / 3e-4), as in the
  diagnostics.
* DAgger keeps duplicate states, so the states of a cycle in a timed-out episode get a large
  weight.
* The exclusion of held-out states leaves small holes in the DAgger data. A model for later use
  could be trained without it; M1 keeps it to have a clean held-out number.
* The per-round benchmark has 100 starts per map (standard error of the mean catch rate about
  0.01); the final evaluation has 200.

## 9. What was run before this file was frozen

None of these is a result of M1.

* Unit tests: `tests/test_rl_imitm1.cpp` (resume of training, DAgger and control; the count of
  resumes; a damaged checkpoint; a run that is asked for fewer rounds than it has; exclusion of
  held-out states; control steps) and the existing fast test suite.
* Timing (samples per second per process; 12,000 samples of the 4-map subset per epoch, mean of
  2 epochs). Wide network: four 1-thread processes 970-1,000; two 2-thread processes 1,625-1,645;
  two 2-thread processes next to a 1-thread job of the existing network 1,635-1,675 (the
  existing network then 5,440); two 1-thread processes next to two 1-thread jobs of the existing
  network 910-925 (existing 6,880); one 3-thread process next to a 1-thread job of the existing
  network 2,070 (existing 5,770). One process alone, 1 / 2 / 3 / 4 threads: 870-955 / 1,884 /
  3,000 / 2,690; existing network alone 8,000. The diagnostics run had 1,160-1,240 for four
  1-thread processes; this was not reproduced on the day this file was written, and the
  estimates use the slower numbers.
* Identity of the default path: the 4-map runs `d3/m4_base_shared` (DAgger) and
  `d2/m4_base40_shared` (training) of the diagnostics were repeated with the new binary and no
  new key; `dagger_log.csv`, `train_log.csv` (all columns but the seconds) and
  `dagger_bench.csv` are equal to the committed files.
* Resume in a new process (section 6): 12,000 samples of the 4-map subset per epoch, wide
  network, killed after epoch 1 and resumed many times from a copy of that state; 1, 2 and 3
  threads; with and without the discarded pass. Only the equality of the final model files was
  looked at.
* Memory: one DAgger process on the 24 training maps with the registered model, 0 rounds, 2
  benchmark starts per map: peak 1.06 GB. It printed the registered model's known values.
* **Pipeline smoke**: `scripts/run_imitm1.sh --smoke` into scratch directories: 2 training maps
  of the 4-map subset, 3 / 4 epochs, 2 DAgger rounds of 2 epochs (3 in the extension), 5 starts
  per map; 2 other training maps stand in for the validation maps, which the smoke does not
  read. Once without interruption and once with 16 interruptions: 13 times `kill -9` of the
  whole process group (during the base trainings, the DAgger rounds, the extension and the
  final evaluation), once TERM to the runner (its jobs were stopped), once `kill -9` of the
  runner alone (its jobs went on; a second start was refused by the lock), and one stop of the
  test script itself. All 58 compared files (logs, benchmark rows, DAgger states, every model,
  24 final evaluation files) of the interrupted run are equal to the uninterrupted one, but the
  seconds columns; the same 58 files are equal to a smoke made before the review fixes. In the
  interrupted run `resumes=N` was 6, 3, 5, 4, 2, 1 (W0, B200, WD, WC, BD, BC), the number of
  starts of each job that found a checkpoint. Also checked: a start without `--extend` after
  the extension was started is refused, also after a killed final evaluation; the evaluation is
  refused while WD or WC is not finished with the rounds of the run; a start on a finished run
  changes no file but the invocation count. The path "rule says no extension, straight on to
  the evaluation" was run once on a copy of the smoke with a hand-written `EXTENSION.txt`.
  An earlier smoke, before the discarded pass existed, showed the difference described in
  section 6 in one arm (WD, after its third resume).
  The smoke models are far from trained (catch rate 0.2-0.4); their numbers were not used to
  choose anything.
