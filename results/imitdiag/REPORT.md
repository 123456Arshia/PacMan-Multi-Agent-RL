# Imitation diagnostics: report

Protocol (fixed before the run): `PROTOCOL.md`. Measured tables: `TABLES.md`. Raw data: `d1/`, `d2/`,
`d3/`. This file reads the tables with the rules of the protocol, and lists the limits and the
deviations.

**Everything here is one seed.** D2 and most of D3 use 4 of the 24 training maps. The 18 test maps
were not read. The validation maps were used in two ways only: as a monitoring column during the D2
training runs (no reported number depends on it), and for one final evaluation of the 24-map DAgger
model.

## Summary

| question | answer | status |
|---|---|---|
| D1. Does the input tell all states apart, and are the labels consistent? | Yes. 0 colliding inputs in 209,136,520 states, for all three inputs. | measured, exact; true by construction (see D1) |
| D2. Can the existing network (88k parameters) fit the trained states? | On 4 maps yes: valid rate 1.000 after 200 epochs (0.958 after 40). | measured, 4 maps, one seed |
| D2. Was the 0.93 of the 24-map run a limit of the architecture? | Not shown either way. On 4 maps the limit was training length. On 24 maps it can be training length or too many maps for 88k parameters; this was not separated. | open |
| D2. Does a perfect fit give a policy that catches? | No. With a perfect fit: valid rate 0.91-0.93 on new states of the same maps, 0.76-0.81 in the network's own episodes, catch rate vs P5 0.51-0.66 (thresholds 0.95 / 0.90). | measured, 4 maps, one seed |
| D2. Do the stride-2 convolutions lose needed information? | Not supported. | measured, by the fixed rule |
| D3. What happens with DAgger? | The catch rate rose during the DAgger rounds in all five runs. Best: wide network, per-ghost head, 4 maps, 0.655 -> 0.943. Existing network, 24 maps: 0.381 -> 0.619. | measured (before / after) |
| D3. Is the rise caused by the added states, and not by the extra epochs? | Not measured. The control with the same extra epochs and no DAgger was not run. | hypothesis |
| Unseen maps | DAgger on the training maps did not help: validation catch rate 0.059 -> 0.023. | measured, one model |

## D1. Observation sufficiency and label consistency

**What was done.** Every ordered non-terminal state with finite T of the 24 training maps was
enumerated: 209,136,520 states. The maps have 3.6 to 13.2 million states each (the protocol says "4
to 13 million"; the smallest map, `rooms_nb_s1003`, has 3,604,986). For each of the three inputs
(plain, ego, ego+dist) and each decision maker (both ghosts together, ghost 0 alone, ghost 1 alone)
the states were grouped by input.

**Result.** In all nine combinations the number of distinct inputs equals the number of states. There
is no group of two or more states, so no unavoidable error, and the bound on the valid rate is
1.000000 for both heads. The same count with hashes of the exact encoder output on the 329,112
distinct labelled states gives the same. No wall plane is shared between two maps.

**Reading (fixed rule).** Every bound is at least 0.999, so observation sufficiency and label
consistency are ruled out as the cause of the 0.93, for the encodings as they are.

**What this result is worth.** It is true by construction, and it is a weak statement. The positions
of Pac-Man and of the two ghosts are one-hot planes, and the wall plane is different for every own
cell and for every map. So two different states must give two different inputs. D1 only rules out
missing information and contradicting labels. It does not say how easy the mapping from input to
action is to learn. That is the question of D2.

**Structure of the label sets** (descriptive; it does not depend on the input):

| states | n | `A*` is not a product set | per-ghost argmax of the marginals is not optimal | both ghosts on one cell |
|---|---|---|---|---|
| all states, 24 maps | 209,136,520 | 4.550% | 0.035% | 0.480% |
| labelled, on-trajectory | 192,000 | 2.372% (4,555) | 0.370% (710) | 1.314% |
| labelled, uniform | 192,000 | 4.434% | 0.040% | 0.521% |

All percentages are of the states in the row. On the on-trajectory states, the simple per-ghost rule
fails in 710 of 192,000 states (0.370%); that is about one in six of the 4,555 states where the two
ghosts cannot choose independently. It is a small extra difficulty for the per-ghost head. It is far
too small to explain a valid rate of 0.93.

## D2. Capacity and optimisation

4-map subset, `obs=ego+dist`, last epoch (no model selection). "Valid, trained" is the mean of the
on-trajectory and the uniform rate on all trained states. The catch rate is on the first 100 benchmark
starts of each map (400 episodes; standard error up to 0.025).

| arm | head | parameters | epochs | valid, trained | valid, held-out novel | valid in own episodes | catch vs P5 |
|---|---|---|---|---|---|---|---|
| reg24 (the registered 24-map model) | per-ghost | 88k | 40 | 0.966 | 0.910 | 0.772 | 0.487 |
| reg24 | centralized | 90k | 40 | 0.946 | 0.907 | 0.778 | 0.497 |
| base40 (existing network) | per-ghost | 88k | 40 | 0.958 | 0.910 | 0.784 | 0.440 |
| base40 | centralized | 90k | 40 | 0.975 | 0.917 | 0.780 | 0.510 |
| base200 (existing network) | per-ghost | 88k | 200 | 1.000 | 0.920 | 0.805 | 0.647 |
| base200 | centralized | 90k | 200 | 1.000 | 0.910 | 0.797 | 0.595 |
| wide (channels x4, FC 256) | per-ghost | 1.39M | 60 | 1.000 | 0.932 | 0.812 | 0.655 |
| wide | centralized | 1.40M | 60 | 1.000 | 0.923 | 0.794 | 0.603 |
| s1 (first conv stride 1) | per-ghost | 0.31M | 60 | 0.999 | 0.922 | 0.774 | 0.532 |
| s1 | centralized | 0.32M | 60 | 1.000 | 0.910 | 0.760 | 0.552 |
| s1w2 (stride 1, channels x2, FC 256) | per-ghost | 2.48M | 30 | 0.999 | 0.922 | 0.786 | 0.512 |
| s1w2 | centralized | 2.49M | 30 | 1.000 | 0.918 | 0.781 | 0.532 |

"per-ghost" is the head `shared`, "centralized" is the head `joint`. The single-map table and the
per-map catch rates are in `TABLES.md`.

**Reading (fixed rules).**

* **base200 fits** (1.000 >= 0.99; it first reaches 0.99 at epoch 50-55). The rule says: "the
  registered network can fit; the 0.93 of the registered run was training length or the number of
  maps per parameter, not the architecture". Both explanations stay open for the 24-map run. On 4
  maps, 40 epochs was too few. The existing network was never trained long on 24 maps. The only
  24-map data point does not show that it can fit them: in D3 it got 40 more epochs on the 24 maps
  plus the DAgger states, the loss stayed at 0.195-0.201 and the valid rate on the trained states
  fell from 0.953 to 0.942.
* **Stride hypothesis: not supported.** s1 is within 0.005 of base200 (0.9997 against 0.9999).
* **Single map.** Every arm fits except base40 with the per-ghost head (0.970); base40 with the
  centralized head is at the limit (0.990). The single-map runs have 4 times fewer gradient steps.
* **Second question: does a perfect fit give a policy that catches? No.** No arm reaches the
  thresholds (valid rate in its own episodes >= 0.95, catch rate >= 0.90). The best values are 0.812
  and 0.655. On the hardest map, `maze_nb_s1001`, no arm catches in more than 0.17 of the episodes.
* Larger networks reach the fit in fewer epochs (wide: epoch 15-20). They do not give a clearly better
  policy than base200 (catch 0.655 / 0.603 against 0.647 / 0.595; the differences are inside the
  noise).

**Best architecture for D3: a tie.** The rule picked `wide` (mean trained valid rate 0.999896) over
base200 (0.999879) and s1 (0.999705). The margin over base200 is 0.000017, about one state out of
57,612 per head. With one more wrong state there would have been no second architecture in D3. So
`wide` is used in D3 as "a larger network", not as "the network that fits better".

**Validation maps in D2.** `pm_imit train` evaluates the validation-map states during training
(24,000 states; the `val_valid` column of every `d2/*/train_log.csv`) and writes a `best.pt` chosen on
that column. `best.pt` is not used anywhere here; every number is from `last.pt`. The monitored
values at the last epoch: 0.57-0.61 for all arms trained on 4 maps (wide 0.605 / 0.599, base200
0.588 / 0.573), 0.44-0.52 for the arms trained on one map. For comparison, the registered model
trained on 24 maps had 0.654. So a larger network trained on 4 maps is not better on unseen maps
than the existing one. These values were only looked at; no test of unseen maps was planned for D2.

## D3. DAgger

Four rounds. Benchmark catch rate vs P5 and valid rate in the network's own benchmark episodes, round
0 -> round 4. 4-map runs: 400 episodes (standard error up to 0.025). 24-map run: 2,400 episodes
(up to 0.010).

| run | network | catch vs P5 | valid in own episodes | valid on trained states | last-round gain in catch |
|---|---|---|---|---|---|
| 24 maps, per-ghost | existing | 0.381 -> 0.619 | 0.711 -> 0.778 | 0.953 -> 0.942 | +0.013 |
| 4 maps, per-ghost | existing | 0.440 -> 0.723 | 0.784 -> 0.831 | 0.958 -> 0.964 | +0.073 |
| 4 maps, centralized | existing | 0.510 -> 0.752 | 0.780 -> 0.857 | 0.975 -> 0.966 | +0.035 |
| 4 maps, per-ghost | wide | 0.655 -> 0.943 | 0.812 -> 0.947 | 1.000 -> 1.000 | +0.073 |
| 4 maps, centralized | wide | 0.603 -> 0.845 | 0.794 -> 0.909 | 1.000 -> 1.000 | +0.013 |

**Reading (fixed rule).**

* Existing network, 4 maps: catch below 0.90 and the valid rate in its own episodes up by less than
  0.10 (+0.047 per-ghost, +0.077 centralized). The rule reads: "not a coverage problem at this scale:
  the network does not fit the states it visits even when they are labelled". The second half agrees
  with the tables: after 8 epochs per round its valid rate on the DAgger states is 0.957 / 0.964 and
  the loss is still 0.11. The rule did not foresee that the catch rate rises by 0.28 / 0.24 at the
  same time. Both facts are reported.
* Wide network, per-ghost head: catch 0.943 >= 0.90. The rule reads: "compounding errors / state
  coverage was the main gap; the network can hold a catching policy on these maps".
* Wide network, centralized head: catch 0.845 < 0.90, valid rate in own episodes up by 0.115. The rule
  reads: "state coverage is part of the gap, not all of it".

**What is measured and what is not.**

* Measured: the mean catch rate rose in every round of every run.
* Three runs were still rising clearly at round 4: wide per-ghost (+0.073 in the last round) and the
  two existing-network runs on 4 maps (+0.073, +0.035). Two runs gained only about 0.013 in the last
  round, which is inside the noise: the 24-map run (0.606 -> 0.619) and wide centralized (0.833 ->
  0.845). Single maps also went down between rounds (wide, `maze_b_s1002`: 0.99 -> 0.95 / 0.97).
* With the wide per-ghost network three of the four maps end at 0.97-1.00, and the hardest map
  (`maze_nb_s1001`) went from 0.17 to 0.80.
* **Not measured: that the added states cause the rise.** Each DAgger run also adds 32 epochs of
  training (40 on 24 maps), and D2 shows that more epochs alone raise the catch rate a lot. Existing
  network, 4 maps, no DAgger: 40 -> 200 epochs gives 0.440 -> 0.647 (per-ghost) and 0.510 -> 0.595
  (centralized). With DAgger it ends at 0.723 and 0.752. So at most about +0.08 and +0.16 can be
  credited to DAgger and not to training length, with one seed and a standard error of about 0.025.
  For the wide network the round-0 model already has a loss of 0.0009, so more epochs on the same
  states could hardly change it; DAgger is the likely cause there. But the control "wide network, 32
  more epochs, no DAgger" was not run.

**The held-out column of the round tables is not clean.** The DAgger collection leaves out only the
benchmark start states (as the protocol says). It does not leave out the held-out states. So from
round 1 on, some held-out "novel" states are visited, labelled and trained on. The collection was
replayed from the saved round models (the replay gives the logged state counts and collection catch
rates exactly). Held-out novel states whose position (Pac-Man cell and the two ghost cells in any
order) is in the DAgger data after round 4:

| run | held-out novel states | of them collected | valid, all (round 0 -> 4) | valid, never collected (round 0 -> 4) |
|---|---|---|---|---|
| 4 maps, per-ghost, existing | 5,291 | 123 (2.3%) | 0.912 -> 0.917 | 0.913 -> 0.915 |
| 4 maps, centralized, existing | 5,291 | 120 (2.3%) | 0.917 -> 0.923 | 0.918 -> 0.922 |
| 4 maps, per-ghost, wide | 5,291 | 167 (3.2%) | 0.932 -> 0.952 | 0.933 -> 0.950 |
| 4 maps, centralized, wide | 5,291 | 142 (2.7%) | 0.923 -> 0.930 | 0.924 -> 0.928 |
| 24 maps, per-ghost, existing | 30,257 | 396 (1.3%) | 0.892 -> 0.892 | 0.894 -> 0.892 |

Almost all collected states are on-trajectory states (for the wide per-ghost run 157 of the 2,097
held-out on-trajectory states, 7.5%, and 10 of the 3,194 uniform ones). The last column is the clean
number. For the wide per-ghost network the rise on never-collected states is 0.933 -> 0.950 (87 of
5,124 states), so most of the rise in the round table is real. For the other runs the change is
0.002-0.004. The benchmark starts are clean: none of the first 100 benchmark starts of any map is in
the DAgger data of the four 4-map runs (1 of 2,400 in the 24-map run).

**Two definitions of the valid rate.** In the round tables of `TABLES.md`, "trained valid" and
"held-out novel valid" are pooled over all states. D2 and the last D3 table use the mean of the
on-trajectory and the uniform rate. This is why the 24-map model shows 0.892 in one table and 0.890
in the other.

**Unseen maps (descriptive).** The 24-map DAgger model on the 6 validation maps, round 0 -> round 4:
catch rate 0.059 -> 0.023 (1,200 episodes), valid rate 0.586 -> 0.557 on on-trajectory states and
0.723 -> 0.717 on uniform states. DAgger on the training maps does not help on new maps. The protocol
named this as the expected result.

## What follows

Measured:

* The input holds the full state and the labels are consistent (by construction).
* On 4 maps the existing network fits the labelled states exactly when trained long enough.
* A network that fits the labelled states exactly is still far from the oracle on the same maps.
* During DAgger rounds the catch rate rose, up to 0.943 for the wide per-ghost network on 4 maps.
* The per-ghost and the centralized head do not differ in a consistent way.

Hypotheses (not tested here):

* The main cause on the training maps is compounding errors: the network drifts into states the
  oracle never visits. This fits D2 and D3, but the control without DAgger is missing.
* A larger network matters for holding a correct policy on the larger set of states, not for fitting
  the original labels. Between the 0.943 (wide, 4 maps) and the 0.619 (existing, 24 maps) the network
  size and the number of maps both change, so they cannot be separated.
* Near-oracle ghosts on all 24 training maps are reachable with a wide network, DAgger and enough
  training. Not run.
* Unseen maps are a separate problem.

## Limits

* One seed for every arm. No difference between two arms is tested.
* 4 of the 24 maps for D2 and four of the five D3 runs. Statements about 24 maps: D1 and the one
  24-map DAgger run with the existing network only.
* Missing controls: the existing network trained long on 24 maps; the wide network with the same
  extra epochs and no DAgger; the existing network with more epochs per DAgger round; the wide
  network with DAgger on 24 maps.
* The existing network started DAgger from the under-trained 40-epoch model.
* Catch rates on 100 starts per map have a standard error of up to 0.05 per map.
* The held-out column of the D3 round tables is slightly contaminated (see D3).
* DAgger keeps duplicate states, so the states of a cycle in a timed-out episode get a large weight.

## Deviations from the protocol

1. **The run was interrupted and resumed.** The first start ran D1, pool 1 and eval 1, and stopped
   during pool 2, about 2 h 20 min after the start. The two s1w2 runs on 4 maps were already finished.
   `scripts/run_imitdiag.sh` was started again and skipped every finished job. The jobs that were in
   progress were run again from scratch: the two wide DAgger runs (a DAgger job deletes its directory
   and starts at round 0) and the two s1w2 single-map runs. The two existing-network DAgger runs on 4
   maps ran only after the resume. Every job is deterministic given its seed, and the binary was the
   same before and after (`build_source_digest` is equal in all 25 `train.txt` / `dagger.txt` files and
   `build_matches_source=yes`). The field `git_commit` in these files has three values, because
   interim results were committed while the run was going on; the source code did not change.
2. **Time.** The protocol planned about 2 h 30 min and a limit of 3 h, with the s1w2 runs to be cut
   first. With the interruption the run ended about 3 h 30 min after the first start (2 h 20 min + 67
   min of computing, and a pause). Nothing was cut; the s1w2 runs on 4 maps were already finished
   when the limit came near.
3. **Paths.** The run was made in a second checkout, so the script defaults were not used. The
   command was `scripts/run_imitdiag.sh --tables runs/imitdiag/tables_ro --data runs/imitdiag/data_ro
   --reg <the model directory of the imitation experiment>` (rebuilt from the config fields of the
   output files). `runs/imitdiag/tables_ro` and `runs/imitdiag/data_ro` are local read-only links to
   `runs/imit/tables` and `runs/imit/data` of the imitation experiment; they are not in the
   repository. `--reg` was given as an absolute path; the `init=` line of
   `d3/full24_shared/dagger.txt` was rewritten by hand to the repository-relative path
   `runs/imit/models/shared_ego-dist_s0/last.pt`. Nothing else in the raw files was edited.
4. **Sizes.** The protocol says 57,600 trained states and 225 steps per epoch on the 4-map subset,
   14,400 on the single map, and 345,600 on 24 maps. The state sets hold 57,612 (226 steps per
   epoch), 14,421 and 345,127 trained states: the 10% held-out split is not exact.
5. **Optional and not-run arms.** The s1w2 single-map runs (optional in the protocol) were run. The
   deeper network (`arch=deep`) was not run, as the protocol says.
6. **Logs.** The protocol lists `logs/` as an output under `results/imitdiag/`. The log files are
   written there, but `.gitignore` ignores `*.log`, so they are local and not in the repository. All
   CSVs and the `train.txt` / `dagger.txt` files are in the repository.
7. **`TABLES.md`** was generated again after the review, with one added paragraph at the top of the
   D3 section (how to read the round tables). No number changed.
8. **Added after the run (not in the protocol):** the replay of the DAgger collection that gives
   the table of collected held-out states in D3. It reads the saved round models and the training
   maps only. The replay tool is a scratch program, not part of the build; its source and its
   outputs are kept in `replay/`. The numbers of that table need the saved round models (not in the
   repository) and cannot be rebuilt from the committed CSVs alone.
