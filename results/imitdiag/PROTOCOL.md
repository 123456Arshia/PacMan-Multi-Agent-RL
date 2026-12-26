# Imitation diagnostics: protocol (pre-registration)

Written and committed before any run of these diagnostics. Section 6 lists exactly what was run
before this file was frozen (unit tests, timing and pipeline smokes into scratch directories).

## 0. Question

The imitation experiment (`results/imit/`, research log entry 20) ended in the branch "training
maps not ok": at the final epoch the valid rate was about 0.93 on trained states, 0.87-0.89 on
novel held-out states of the training maps, about 0.70 on the states of the model's own episodes,
and the catch rate vs P5 on the training maps was about 0.36 (thresholds 0.95 / 0.90).

The owner's tree says for this branch: investigate **encoder capacity, optimisation, label
consistency and observation sufficiency** before changing RL. It is not proof that the network is
too small. Three diagnostics, one per group of suspects:

* **D1** observation sufficiency and label consistency. Exact, no learning.
* **D2** capacity and optimisation: can anything fit the trained states?
* **D3** compounding errors: does DAgger close the gap between labelled states and the policy's
  own states?

Hard rules. The 18 test maps are not read by anything here. Training maps are used for every
diagnostic; validation maps only for monitoring (the per-epoch validation column of `pm_imit
train`, and one evaluation of the 24-map DAgger run). `pm_train`, `pm_eval`, `pm_imitate` and the
default `pm_imit train|states|episodes` are unchanged: all new behaviour is behind new keys
(`arch`, `width`, `fc`, `eval_every`) and new commands (`obsdiag`, `dagger`). Labels are `T_p5`
(`results/imit/LABELS`), H = 100, as in the imitation experiment. Its tables, state sets and
models are reused read-only.

## 1. D1: observation sufficiency and label consistency

**States.** Every ordered state (p, g0, g1) of each of the 24 training maps that is non-terminal
and has finite `T_p5`: the whole state space, not a sample (4 to 13 million states per map).
Code: `src/rl/imit_diag.hpp`,
`pm_imit obsdiag`.

**(a) Colliding inputs.** For each observation variant (plain, ego, ego+dist):

* Per-ghost input = all planes + the context without the time feature t. (t is drawn at random
  in training and the tables are stationary, so t carries no information about `A*`.) The slot
  one-hot is part of the input.
* The states are grouped by input. Three decision makers:
  * **joint**: the pair of both ghosts' inputs; acceptable actions = `A*(s)` (16 bits).
  * **ghost 0 / ghost 1**: that ghost's input; acceptable actions = its marginal set
    {a_i : some joint action of `A*(s)` uses a_i}. This is the necessary condition for a
    per-ghost head.
* Reported per map and pooled: distinct inputs, groups of two or more states, groups whose
  members have **no common acceptable action**, groups holding two members with disjoint sets,
  and `unavoidable` = sum over groups of (size - the largest number of members that accept one
  action). `unavoidable` is the exact minimum number of errors of a deterministic function of
  that input for the joint decision maker, and a lower bound for a per-ghost head.
* **Upper bound on the valid rate**: joint head `1 - unavoidable_joint / states`; per-ghost
  head `1 - max(unavoidable_joint, unavoidable_g0, unavoidable_g1) / states`. If no input
  collides at all, both ghosts see the state exactly and any assignment state -> joint action in
  `A*` is realisable by per-ghost functions, so the bound 1 is then exact for both heads.
* **How the enumeration is done.** Hashing the 4,060 floats of every input of every state would
  take about an hour. The enumeration uses a key built from the real encoder's own output
  (`ObsKeyTable`): a hash of the encoded wall plane per ghost cell, the encoded index of every
  cell, a hash of the encoded distance plane per (Pac-Man, ghost cell), and the slot. Two checks
  tie the key to the encoder: (i) on all distinct labelled states of each map the keys and the
  hashes of the full encoder output (`obs_input_hash`) must induce the same partition
  (`obs_check.txt`, the command fails otherwise); (ii) the collision count is repeated on those
  labelled states, all 24 maps pooled, with the full hashes. Across maps the enumerated counts
  are summed; this is the pooled count if no encoded wall plane is shared between two maps,
  which is checked and reported.

**(b) Factorisation, independent of the observation.** Over all states, and over the labelled
on-trajectory and uniform states: fraction where `A*(s)` is not the product of its marginal
sets; fraction where the per-ghost argmax of the marginals of the uniform distribution over
`A*(s)` is not in `A*(s)` (ties to the lowest index; and "for some tie-break").

**(c) Symmetry.** States with both ghosts on one cell: the two inputs differ only in the slot
one-hot. Count them, and those among them where `A*(s)` holds no joint action (a, a), i.e. the
ghosts must act differently. Reported over all states and over the labelled on-trajectory states.
Swapping the ghosts maps a state to another state with the swapped label set, so it is not a
conflict; it is covered by (a) through the slot feature.

**Reading (fixed now).** If a bound is below 0.999 for some head and observation, observation
sufficiency / label consistency is a real limit for that configuration and is reported as such.
If every bound is at least 0.999, these two suspects are ruled out as the cause of a trained-state
valid rate of 0.93, for the encodings as they are; (b) and (c) are then descriptive: they say how
hard the factorised head's job is, not what it cannot do.

## 2. D2: capacity and optimisation

**Data.** The existing state sets (8,000 on-trajectory + 8,000 uniform per map, 10% held out).

* **4-map subset** (`lists/sub4_set.txt`): `maze_b_s1002` (maze, bordered), `maze_nb_s1001`
  (maze, borderless), `rooms_b_s1001` (rooms), `open_nb_s1001` (open). The first map of each
  family in `maps/e3/train_maps.txt`, with two bordered and two borderless. 57,600 trained
  states, 225 gradient steps per epoch.
* **Single map** (`lists/single_set.txt`): `maze_b_s1002`. 14,400 trained states, 57 steps per
  epoch.

**Arms.** `obs=ego+dist`, heads `shared` and `joint`, seed 0, Adam, batch 256, lr 1e-3 with a
cosine to the stated final value. One seed: differences between arms are descriptive.

| arm | network | epochs | final lr | measured s / epoch (4-map) |
|---|---|---|---|---|
| base40 | the registered network (conv s2, conv s2, FC 64; 88k-90k parameters) | 40 | 1e-4 | 6 |
| base200 | the same | 200 | 3e-4 ("constant-ish") | 6 |
| wide | channels x4 (64, 128), FC 256, strides as registered (`width=4 fc=256`; 1.40M parameters, joint) | 60 | 1e-4 | 44 |
| s1 | registered widths, **first conv stride 1** (`arch=s1`; the FC layer then reads 32 x 10 x 15; 0.32M) | 60 | 1e-4 | 25 |
| s1w2 | first conv stride 1, channels x2, FC 256 (`arch=s1 width=2 fc=256`; 2.49M) | 30 | 1e-4 | 91 |

* Each arm runs on the 4-map subset with both heads. base40, base200, wide and s1 also run on
  the single map with both heads, with the same number of epochs (so 4 times fewer gradient
  steps: stated with the results). s1w2 runs on the single map too if pool 2 has room (it is
  listed after the DAgger runs).
* The new networks (`ImitNetX`) end in a plain linear head: 4 outputs per ghost for `shared`
  (no dueling streams; the policy is a softmax, where a value stream cancels), 16 for `joint`.
* s1w2 has only 30 epochs because of its cost; it is the "wider and no resolution loss in the
  first layer" arm. A deeper variant (`arch=deep`) is implemented and tested but not run: at 93
  s / epoch with width 2 it does not fit.
* Reference rows: the registered 24-map models `shared_ego-dist_s0`, `joint_ego-dist_s0`
  (last.pt) evaluated on the same 4 maps and on the single map ("reg24").

**Recorded.** Per epoch: the training loss. Valid rates on the trained-state monitor subsample
(500 per map and kind), on the novel held-out states and on the validation maps: every epoch
for base40, every 5th epoch and at the last for the other arms (`eval_every=5`; this only saves
time). At the end, for last.pt (no selection): the valid rate on **all** trained states and on
the held-out states (`pm_imit states`), and the catch rate vs P5 with the on-policy valid rate
from the first 100 starts per map of the benchmark start files
`maps/e3/starts/<map>_imit_train.txt` (`pm_imit episodes limit=100 tables=...`, eval-ties
seed 0).

**Criterion.** "Fits" = valid rate on all trained states (mean of the on-trajectory and the
uniform rate, as in the imitation report) **>= 0.99**. Reading, fixed now:

| outcome on the 4-map subset | reading |
|---|---|
| base200 fits | the registered network can fit; the 0.93 of the registered run was training length or the number of maps per parameter, not the architecture |
| base200 does not fit, wide fits | width (capacity) |
| base200 does not fit, s1 fits | resolution lost by the first stride-2 conv |
| no arm fits on 4 maps, some arm fits the single map | the maps interfere: capacity across maps |
| no arm fits the single map | not a capacity question at these sizes: optimisation or the encoding; look at the loss curves |

**Stride hypothesis** (the stride-2 convs on the 20 x 29 grid lose exact wall / position
information). Tested by s1 against the registered network: supported if s1 fits and base200 does
not, or if s1's trained valid rate exceeds base200's by at least 0.02 although s1 has 3.3 times
fewer epochs; not supported if s1 is within 0.005 of base200 or below it. Anything between is
reported as inconclusive.

**Second question, same runs.** Does fitting the labelled states give a policy that catches? The
thresholds of the imitation protocol are kept: on-policy valid rate >= 0.95, catch rate vs P5
>= 0.90. It was already stated there that a high valid rate on labelled states need not give a
high catch rate; D2 measures how far this goes when the fit is nearly perfect.

**Best architecture for D3** (rule): of wide and s1, the arm with the higher trained valid rate
on the 4-map subset (mean of the two heads; ties to s1, the cheaper one). If it is not above
base200's, the best architecture is the registered one and D3 has no second architecture.

## 3. D3: DAgger

`pm_imit dagger`, on the 4-map subset, `obs=ego+dist`, heads `shared` and `joint`, seed 0.

* **Round 0** is the D2 model: `m4_base40_<head>/last.pt` for the existing architecture,
  `m4_<best>_<head>/last.pt` for the best architecture. So round 0 of D3 is a D2 result.
* **Rounds 1-4.** The current policy plays greedily against P5 from **100 fresh protocol-R
  starts per map** (stream `imitdiag-dagger-start-<map>`, seed, round; redrawn while the start
  or its slot-swapped twin is in the map's benchmark start file). No mixing with the oracle.
  Every visited pre-step state with finite T is labelled with `A*(s)` from the tables and added
  (duplicates are kept: they are the policy's own state distribution). Training then continues
  from the current weights for **8 epochs** on the original trained states plus all DAgger
  states so far, lr cosine 5e-4 -> 1e-4, Adam (its state starts fresh in round 1 because a
  D2 snapshot does not store it). Everything is keyed by seed and round, so a run is
  deterministic (tested).
* **Per round**: valid rate on all original trained states, on the novel held-out states and on
  the aggregated DAgger states; catch rate and on-policy valid rate of the collection episodes
  (the previous round's model on starts it has never seen); catch rate vs P5 and on-policy valid
  rate on the first 100 benchmark starts per map (the same starts as D2).
* **24-map run** (`full24_shared`): head `shared` (the layout RL uses), the **registered
  network**, round 0 = the registered model `shared_ego-dist_s0/last.pt`; 4 rounds, 50 starts
  per map per round, 10 epochs per round on the 345,600 trained states plus the DAgger states;
  per round the benchmark evaluation on the 24 training maps (100 starts each). Round 0 and
  round 4 are then evaluated once on the validation maps (state sets and all 200 starts per
  map). The registered network is used whatever D2 says, because a wider one would cost 4 to 15
  times more per epoch on 24 maps. It runs in pool 1, next to D2.

**Reading, fixed now.** With the existing architecture on the 4-map subset:

| outcome after 4 rounds | reading |
|---|---|
| benchmark catch >= 0.90 | compounding errors / state coverage was the main gap; the network can hold a catching policy on these maps |
| on-policy valid up by >= 0.10 but catch < 0.90 | state coverage is part of the gap, not all of it |
| on-policy valid up by < 0.10 | not a coverage problem at this scale: the network does not fit the states it visits even when they are labelled |

The same table is read for the best architecture. The validation numbers of the 24-map run are
descriptive: DAgger adds no information about unseen maps, so no change there would be the
expected result.

## 4. Order and cost

`scripts/run_imitdiag.sh` (resumable; one thread per process, 4 processes):

1. `d1`: about 3 minutes (6 s per map with 4 threads, measured on one map).
2. `pool1`: the D2 runs of base40, base200, wide, s1 (4-map and single map, both heads: 16 runs)
   and the 24-map DAgger run. Estimate from the measured seconds per epoch: 4-map runs
   2 x (4 + 21 + 44 + 25) = 188 process-minutes, single-map runs a quarter of that, the 24-map
   run about 45: about 280 process-minutes, **about 75 minutes wall**.
3. `eval1`: state metrics and episodes of the 16 runs and the reference rows; best architecture.
   A few minutes.
4. `pool2`: s1w2 on 4 maps (2 x 46 min), DAgger with the best architecture (2 runs; about 50
   min each if it is wide, 30 if s1), s1w2 on the single map (2 x 12), DAgger with the existing
   architecture (2 x 6): about 220 process-minutes, **about 55-60 minutes wall**.
5. `eval2`, `report`: a few minutes.

**Total about 2 h 30 min wall of the 3 h budget.** If pool 2 threatens to pass 3 h, the s1w2
runs are stopped first and reported as not run; nothing else is cut. No seed is added.

Outputs: CSVs and logs under `results/imitdiag/` (`d1/`, `d2/<run>/`, `d3/<run>/`, `logs/`,
`TABLES.md`), models under `runs/imitdiag/` (not committed).

```bash
cmake -S . -B build/imitdiag -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/libtorch
ninja -C build/imitdiag pm_imit
scripts/run_imitdiag.sh        # with --tables / --data / --reg if the imitation run lives elsewhere
```

## 5. Known limits (stated in advance)

* One seed per arm, 4 maps (one per family and border type, not all eight combinations).
  Nothing here is a statement about all 24 maps except D1 and the one 24-map DAgger run.
* D1 is about the inputs as encoded. It says whether the information is there, not whether a
  small convolutional network can extract it; that is D2's question.
* The single-map runs have 4 times fewer gradient steps than the 4-map runs of the same arm.
* s1 differs from the registered network in two ways at once: the first conv keeps the
  resolution, and the FC layer has 3.7 times more inputs (0.32M parameters instead of 0.09M).
  The comparison with `wide` (no resolution change, 1.4M parameters) separates the two only
  roughly.
* DAgger keeps duplicates, so states inside a cycle of a timed-out episode get a large weight.
  That is the policy's own distribution, but it is one choice among several.
* Catch rates on 100 starts per map have a standard error of up to 0.05 per map (0.025 for the
  mean of 4 maps).

## 6. What was run before this file was frozen

None of these is a result of the diagnostics.

* Unit tests (`tests/test_rl_imitdiag.cpp`) and the full existing test suite (7 of 7 ctest
  entries pass).
* Identity check of the default path: `pm_imit train` with the binary of the registered
  experiment and with the new binary, 2 epochs, both heads: identical `train_log.csv` (all
  columns but the seconds) and identical config text.
* **D1 smoke on one map** (`maze_b_s1002`) to time it: 6 s. It printed its counts: no input
  collided for any observation. The D1 result for that map was therefore known when the reading
  in section 1 was written; the other 23 maps were not run.
* **Timing smoke**: 2 epochs of each candidate architecture on the 4-map subset, to fill the
  seconds-per-epoch column of section 2 and to choose the epochs that fit the budget. Their
  monitor values after 2 epochs were printed (0.72-0.91) and were not used to choose arms.
* **Pipeline smoke** of `scripts/run_imitdiag.sh --smoke` into scratch directories (2 epochs per
  run, 1 DAgger round).
