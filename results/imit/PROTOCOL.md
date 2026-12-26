# Oracle imitation on the E3 maps: protocol (pre-registration)

Written before any learning result of this experiment exists. Only two things were run before this
file was frozen: the oracle statistics (section 1; no learning involved) and smoke runs of the
pipeline into scratch directories (section 8; 3 training maps, 2-4 epochs), which are not results.

Revised once after a code review, still before any run of the experiment (section 10 lists what
changed and why). To check the review's points a **verification run** was made into a scratch
directory: 3 training maps (`maze_b_s1002`, `rooms_nb_s1001`, `open_b_s1001`) and 2 validation
maps at the registered state-set sizes, `obs=ego`, both heads, seeds 0 and 1, 40 epochs. Its
numbers are quoted in sections 2, 3, 6 and 8 as the reason for the changes and as timings. They
are not results of this experiment: 3 training maps instead of 24, so nothing about
generalisation can be read from them.

## 0. Question

After E3 and the pilots (research log entries 12-18) the ghosts chase on unseen maps but do not
catch the minimax evader P5 there. That failure mixes two things: what the network can represent
and generalise, and what RL manages to find. This experiment removes RL:

> Can the policy **represent** and **generalise** the optimal two-ghost decisions when it is told
> what they are? Supervised imitation of oracle-optimal joint actions on the 24 E3 training maps,
> measured on training maps (held-out states) and on unseen maps.

Everything is additive. `pm_train`, `pm_eval`, `pm_imitate` and their defaults are unchanged
(no existing source file under `src/` is modified except three `CMakeLists.txt` that list the new
files and targets).

## 1. Oracle

Game: k = 2 ghosts, simultaneous moves, capture by same cell or swap, Pac-Man has STAY + 4 moves,
ghosts 4 moves, borderless maps wrap (the simulator's `pm::step`).

**Why a new table.** The existing table `W(p, a, b)` (`src/exact/forced_table.hpp`) is the forced
capture time when *Pac-Man commits first* each step and the ghosts see his move. P5 maximises W of
the ghosts' best reply and breaks its remaining ties uniformly at random. In the real game the
ghosts do not see the move, so W is not a guarantee.

**Definition** (`src/exact/sim_table.hpp`, value iteration by Jacobi sweeps):

```
T(s) = 0                                                      if s is terminal (p = a or p = b)
T(s) = 1 + min over legal joint ghost actions a_G
               max over a_P in O(s)  T(F(s, a_G, a_P))        otherwise; infinity if not forced
```

`F` is the simulator's transition; a capturing branch (same cell or swap) counts 0. Two option
sets:

* **T_all**: `O(s)` = every legal Pac-Man option. The guarantee against any evader.
* **T_p5**: `O(s)` = the support of P5 at `s`, read from `p5_support()` itself (the P5 code, so it
  cannot drift). The guarantee against the benchmark evader only.

Optimal joint-action set: `A*(s) = { a_G legal : max_{a_P in O(s)} T(F(s, a_G, a_P)) = T(s) - 1 }`.
Always `W <= T_p5 <= T_all`.

**Tests** (`tests/test_exact_simtable.cpp`): a corridor with hand-computed values; a simple cycle
(where two ghosts *do* force capture by going round both ways) and a 3 x 4 open block where
T_all is infinite on 696 of 1,452 non-terminal states although W is forced everywhere; equality
with a brute force through `pm::step` on five small bordered maps for both option sets; `W <= T_p5 <= T_all`;
`A*` non-empty iff T finite; the same brute-force equality on a 48-cell borderless map (a full row
crossed by a full column: both wrap edges, swap captures across them); thread-count independence;
and oracle rollouts in the real simulator:
a uniformly random action of `A*_p5` each step against the real P5 captures within `T_p5(start)`
from every tested protocol-R start, and `A*_all` against P5, P3, P1 (the uniformly random evader)
and P5eta:0.5 within `T_all(start)`, with T strictly decreasing along every trajectory.

**Statistics** on all 48 maps (24 training, 6 validation, 18 test): `results/imit/ORACLE.md`,
`oracle_stats.csv`. These were run for real (214 s of table building and statistics with 4 threads);
they involve no learning.

### Label choice (rule fixed here, applied to training + validation maps only)

> Use **T_all** if on every training and validation map at least 99% of protocol-R starts have
> `T_all <= 90`. Otherwise use **T_p5** if the same condition holds for T_p5. Otherwise STOP and
> report; do not invent labels.

"Protocol-R starts" = all valid ordered protocol-R tuples (protocol R is uniform over them, so the
fraction is an exact probability). The rule is applied to the exact integer counts
(`100 * #starts with T <= 90 >= 99 * #starts`; columns `*_prot_le90_n` and `prot_tuples` of
`oracle_stats.csv`), not to rounded fractions. It is implemented in `scripts/imit_report.py oracle`,
which writes the choice to `results/imit/LABELS`. Test maps are not consulted.

**Outcome: `p5`.** T_all fails the rule: it is forced from every start only on the maze maps
(10 of 30 training + validation maps; on rooms / open maps it is forced from about half of the
starts or almost none; this means no deterministic ghost strategy has a guaranteed capture time
against a worst-case evader, not that a real simultaneous-move evader escapes). T_p5 is forced from every protocol-R start on all 30 maps, with
`T_p5 <= 85`. So **capture is guaranteed in the simultaneous game against P5 on every training and
validation map, but not against an arbitrary evader**. All labels below are `A*_p5`.

Consequence for test maps (stated before any learning; uses oracle statistics only): three of the
18 test maps have no oracle guarantee from at least 99% of starts within 90 steps:
`arena_pillars` (forced from every start, but only 51.6% within 90 steps; the longest takes 142),
`arena_pillars_wrap` (forced from 1.6% of the starts) and `vendored_wrap` (1.2%; already excluded
from every headline in `results/e3/PROTOCOL.md`). The **test headline is the other 15 maps**; the
three are reported separately and never enter a threshold.

## 2. Data

Per map a labelled state set (`src/exact/oracle_data.hpp`, written by `pm_oracle`), fixed by keyed
streams (`Stream` / `stream_key`, data seed 0, the map name in the purpose string):

* **50% on-trajectory states**: the oracle policy (uniformly random action of `A*(s)`) plays
  against P5 from protocol-R starts (`imit-traj-start-<map>`; redrawn while the start is in the
  map's episode start file, slot-swapped twins included); every pre-step state is a sample.
* **50% uniform states**: uniformly random non-terminal states with finite T (`imit-unif-<map>`),
  so that errors off the oracle's trajectories are covered and do not compound unseen.
* **Training maps: 8,000 + 8,000 states each** (equal share per map), 24 maps = 384,000 states.
  **10% held out** as "train-map held-out": every 10th trajectory start with all of its states and
  every 10th uniform state; none of them is trained on. One epoch is therefore about 345,600
  states.
  A held-out state whose position (p, {g0, g1}) also occurs among the training states is not a
  "never trained on" state. It is kept in the file with its own flag (**"seen"**), not trained on,
  and reported separately; the training distribution is untouched. This matters on-trajectory:
  different starts end in the same few states near capture, so the seen states are mostly those.
  With the registered sizes about 30-50% of the held-out on-trajectory states are "seen"
  (verification run: 228 of 779, 349 of 804 and 403 of 792 on the three maps; the review found
  states with `T <= 3` to be 2-7 times rarer among the remaining "novel" ones). Uniform held-out
  states are almost never seen (2-5 of 800). Three held-out sets are therefore reported for the training maps:
  **novel on-trajectory**, **all states of the held-out starts** (novel + seen: the unbiased
  on-trajectory distribution of unseen starts) and **novel uniform**. `REPORT.md` lists the counts
  per map.
  Why this size: the range asked for is 200k-400k per epoch; the upper end is used because a maze
  map contributes only about 150 trajectories per 8,000 on-trajectory states (mean T about 50), and
  the measured cost (section 8) leaves room.
* **Validation and test maps: 2,000 + 2,000 states each**, all evaluation-only. Test-map sets are
  generated only in the test stage.
* Each sample stores `T(s)`, the legal and optimal joint-action masks and the regret of each of
  the 16 joint actions.

**Time feature.** The tables are stationary, so `(H - t)/H` in the observation context must carry
no label information. Training draws `t` uniformly from {0..99} for every sample, afresh in every
epoch (`imit-train-t`). State metrics use a `t` stored with the sample (uniform, fixed,
`imit-t-<map>`). Episodes feed the real `t`, which lies in the trained range.

## 3. Models

Same encoder as the RL networks (conv3x3 s2 -> conv3x3 s2 -> flatten + ctx -> FC64) and the RL
observation encoders. `src/rl/oracle_imit.hpp`.

* **M1 "decentralized"** (`head=shared`): exactly the Shared arm's network (one `DuelingNet`,
  4 outputs per ghost, slot one-hot; 88,213 parameters, 88,357 with the distance plane).
  `pi_i(a_i|s)` = softmax over ghost i's legal actions of its outputs, `pi(a0, a1) = pi_0 pi_1`.
  Greedy decoding = each ghost's own argmax (decentralized execution, `Learner::greedy`).
  (`head=independent`, one network per ghost, is implemented and tested but not in the matrix.)
* **M2 "joint"** (`head=joint`): the encoder applied to both ghosts' observations, the two
  64-feature vectors concatenated in slot order, a linear head to 16 joint logits, illegal joint
  actions masked (89,952 / 90,096 parameters). Greedy = argmax of the 16.
* **Loss, both**: `-log sum_{a in A*(s)} pi(a|s)`. For M1 this is
  `-log sum_{(a0,a1) in A*} pi_0(a0) pi_1(a1)`, which penalises marginals that are individually
  acceptable but combine into a joint action outside `A*`.
* **Observation** (`obs` key): `plain`, `ego` (`obs_egocentric`), `ego+dist` (plus `obs_dist_plane`).
* **Training**: Adam, batch 256, **40 epochs**, learning rate **1e-3 following a cosine to 1e-4**
  over the epochs (constant within an epoch), shuffle stream `imit-shuffle`. Deterministic given
  the seed (tested). No early stopping.
* **Two checkpoints per run**, both evaluated everywhere:
  * **`best.pt`**: after every epoch the oracle-valid rate on the **validation maps'** states
    (both kinds pooled; they are equally many) is measured; the best epoch's snapshot (ties to the
    earliest epoch). It is the run's model for **unseen maps**.
  * **`last.pt`**: the final (40th) epoch; nothing selects it. It is the run's model for the
    **training maps**. Reason: the validation rate is nearly flat over the epochs while the
    training-map quality keeps rising, so the validation-selected epoch is close to arbitrary for
    the question "can the network fit the training maps" (verification run: selected epochs
    2, 4, 5 and 7 of 40; training-map catch rate vs P5 0.12-0.21 at the selected epoch against
    0.46-0.59 at the last).
  Test maps are never read during training or selection.
* **Snapshots**: M1 files are ordinary `pm-snapshot-v1` learner snapshots (arm `shared`), so
  `pm_eval --policy snapshot:PATH` runs them unchanged. M2 files have format `pm-imit-joint-v1`;
  `pm_eval` refuses them, and `pm_imit episodes` runs them through the existing evaluator with a
  small adapter (`ImitEvalPolicy`, same draws from the eval-ties stream as a learner).

## 4. Run matrix

head {shared, joint} x obs {plain, ego, ego+dist} x seeds {0, 1} = **12 runs**, 4 at a time with one
thread each. No cut is needed (section 8).

## 5. Evaluation

Every number is reported for training maps and unseen maps, and by family (maze / rooms / open,
plus handcrafted on the test side) x (bordered / borderless).

1. **Oracle-valid joint-action rate**: fraction of states whose greedy joint action is in `A*(s)`,
   on: training-map trained states, training-map held-out states (the three sets of section 2),
   validation-map states and (final only) test-map states; on-trajectory and uniform states
   separately. A "both kinds" rate is always the **unweighted mean of the on-trajectory rate and
   the uniform rate**, so that the two sides of a comparison do not differ in their mixture. Also each ghost's marginal
   validity (its action belongs to some joint action of `A*`), the mean T-regret
   (`max_{a_P} T(F(s, a, a_P)) - (T(s) - 1)`, capped at 20 steps; an action that leaves the forced
   set counts 20) and the fraction of such "lost" actions.
2. **Full-episode catch rate vs P5** with the real simulator, H = 100, greedy, eval-ties seed 0,
   from the existing benchmark start files: `maps/e3/val_set.txt` (200 starts per map),
   `maps/e3/test_set.txt` (500 per map), and for the 24 training maps the new protocol-R files
   `maps/e3/starts/<map>_imit_train.txt` (stream `startset-imit-train-<map>`, 200 starts, listed in
   `maps/e3/imit_train_set.txt`). Secondary: vs P3 and vs P1.
3. **Excess capture steps**: mean of `T_episode - T_p5(start)` over captured episodes; timeouts
   counted separately. Reference row **oracle** (uniform over `A*_p5`; expected catch rate 1.0 and
   excess <= 0: P5's random tie-breaks can only shorten the guarantee). Against P3 / P1 the oracle
   row is outside its guarantee and `T_p5(start)` is not a bound.
   Other reference rows: scripted **G4**; optionally an RL pilot snapshot (`RL_SNAPSHOT=...`).
4. **On-policy valid rate** (for every policy except the oracle row): over the decisions the
   policy itself makes in its own episodes, in states that still have a forced capture, the
   fraction of joint actions in `A*(s)`; plus the fraction of its decisions made in such states
   (`pm_imit episodes tables=...`, `OracleMonitorPolicy`). This separates "wrong where the oracle
   goes" from "wrong where the policy itself goes".

Every number is given for both checkpoints of a run (`<run>` = best.pt, `<run>@last` = last.pt).
Catch rates are unweighted means over the maps of a split; state rates of one kind are pooled over
the states of the split's maps.

## 6. Thresholds and reading

"ok" = oracle-valid rate **>= 0.95** and catch rate vs P5 **>= 0.90**, both as the mean over the two
seeds of a configuration (head x obs).

* Train side, **last.pt**: valid rate on the **novel held-out states of the training maps** (mean
  of the on-trajectory and the uniform rate) and catch rate on the training maps.
* Unseen side, **best.pt**: the same two numbers on the **15 headline test maps**. Until the test
  stage has run, the report shows the validation maps instead and says so (they selected the
  epoch, so they are provisional).

The report also prints the four numbers with the checkpoints exchanged, without a reading.

Why these values: they are the thresholds of the repository's earlier imitation gate G2
(`pm_imitate`: in-set 0.95, capture 0.90), so the two gates are comparable. They are two separate
requirements. **It is an untested assumption that a valid rate of 0.95 is enough for a catch rate
of 0.90**: P5 needs only one uncorrected error to gain steps, greedy play can cycle, and the
labelled states are not the states the policy itself visits. The verification run already speaks
against it on the maps the models were trained on: valid rate 0.96-0.98 on the trained
on-trajectory states at the last epoch, catch rate vs P5 0.46-0.59 (vs P1 0.84-1.00), and an
on-policy valid rate of only 0.70-0.74. The review's models (2 training maps, 60 epochs) showed the
same: 0.98-0.99 valid, 0.46-0.78 catch. The case is therefore given its own reading in advance:

* **Valid rate ok, catch rate not ok on the training maps** still falls under the first row of the
  tree, but it is not evidence about fitting the labels. It is read with the on-policy valid rate
  (section 5.4) of last.pt on the training maps vs P5: below 0.95 = the policy is wrong mostly in
  states of its own making (errors compound off the oracle's trajectories; the data's state
  coverage is the first suspect); at or above 0.95 = a few wrong decisions per episode are enough
  against P5 (errors at decisive states, greedy cycling). No further threshold is attached.

Decision tree (the owner's):

| Observation | Reading |
|---|---|
| training maps not ok | investigate capacity, optimisation, label consistency, observation sufficiency. **Not** proof that the network is too small. |
| training maps ok, unseen maps not ok | representation of connectivity / topology; generalisation. |
| both ok | the RL gap is exploration / credit assignment / bootstrapping / stability. **Not** proof that exploration is the only RL problem. |

The reading is given for each of the 6 configurations and for the one selected by the mean
validation-map valid rate.

## 7. Order of work, test maps

1. Oracle statistics (done) -> label choice.
2. State sets and start files for training and validation maps; training; validation report.
3. **Test stage, once**, after the validation report is final: test-map state sets, state metrics
   and episodes for both checkpoints of all 12 runs and the reference rows. The runner refuses a second test
   run (`results/imit/TEST_DONE`). Nothing is tuned afterwards.

## 8. Commands and cost

```bash
cmake -S . -B build/imit -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/libtorch
ninja -C build/imit pm_oracle pm_imit pm_starts

scripts/run_imit.sh                                   # oracle starts data train val report
scripts/run_imit.sh --stages "test report"            # once, at the end
```

`scripts/run_imit.sh` is resumable: finished steps are skipped and re-running a finished stage
does nothing. The sizes and map lists of a run are written to `STAMP` in the work and the output
directory; a directory that was filled with other settings (for example by a smoke run) is refused,
and `--smoke` refuses `runs/imit` and `results/imit`. `results/imit/STAMP` is committed with this
file: it holds the registered settings (one thread per training process; `--jobs` is free). The validation and test stages require every
run's `train.txt` (written when training has finished). Tables, state sets and models go to
`runs/imit/` (not committed); CSVs, `ORACLE.md` and `REPORT.md` to `results/imit/`. The single
steps it runs:

```bash
pm_oracle --map M --threads 4 --cache runs/imit/tables --stats-out results/imit/oracle/<map>.tsv
pm_starts --map M --stream startset-imit-train-<map> --count 200 --out maps/e3/starts/<map>_imit_train.txt
pm_oracle --map M --cache runs/imit/tables --labels p5 --dataset-out runs/imit/data/<map>.p5.imitds \
          --traj-states 8000 --unif-states 8000 --holdout-every 10 --seed 0 --evaders P5 \
          --exclude STARTS --starts STARTS --starts-out runs/imit/oracle/oracle_<map>.csv --opponents P5,P3,P1 --limit 0
pm_imit train head=H obs=O seed=S labels=p5 epochs=40 threads=1 data_dir=runs/imit/data out_dir=runs/imit/models/<run>
pm_imit states model=runs/imit/models/<run>/best.pt name=<run> split=val maps=maps/e3/val_set.txt data_dir=runs/imit/data out=...
pm_imit states model=runs/imit/models/<run>/last.pt name=<run>@last ...
pm_imit episodes set=maps/e3/val_set.txt split=val \
          policies='<run>=imit:runs/imit/models/<run>/best.pt;<run>@last=imit:runs/imit/models/<run>/last.pt' \
          opponents=P5,P3,P1 oracle_dir=runs/imit/oracle tables=runs/imit/tables labels=p5 limit=0 out=...
python3 -I scripts/imit_report.py report --out results/imit
```

**Measured** (4 vCPUs):

* Oracle stage, all 48 maps, 4 threads: 3 min 34 s wall (run twice from an empty cache; identical
  statistics). Largest tables: n = 470, 208 MB each; at most two tables in memory at a time.
* Verification run (3 training maps at 8,000 + 8,000 states, 2 validation maps at 2,000 + 2,000,
  4 trainings in parallel with one thread each, `obs=ego`, 40 epochs): 4.9-5.1 s per epoch for
  43,225 training states plus about 16,000 evaluation states, i.e. about 12,000 states per second
  per process; 3.2 min per run. Its validation stage (4 runs x 2 checkpoints + references, 5 maps
  x 200 starts x 3 opponents, state metrics included): 1 min 39 s wall.
* Episodes: about 0.11 ms per simulator step with a network forward pass and the on-policy check.
  Each `pm_imit episodes` process also rebuilds the order-(b) table W of every map with one
  thread (W tables are never stored). On the large test maps that, not the episodes, is most of
  the time (review measurement, `arena_pillars_wrap`, n = 470: 118 s for one model, of which 15 s
  are episodes). Both checkpoints of a run share one process, so W is built once for the two.

**Estimate for the registered run:** one epoch = 345,600 training states + about 86,000 evaluation
states = about 37 s; 40 epochs = about 25 min per run; 12 runs, 4 at a time = **about 75 min**
training. State sets about 5 min. Validation stage (36,000 episodes per run for the two
checkpoints, 13 processes, plus state metrics): about 30-35 min. Test stage (54,000 episodes per
run, the W rebuilds on the large maps): about 45 min. **Total about 2 h 45 min wall** (allow 5 h:
the distance plane and the test stage on the large maps were not timed at full size). This is
below the 10 h limit, so the 12-run matrix is kept whole.

Smoke command (writes only to scratch directories; `--out` and `--work` are required):

```bash
scripts/run_imit.sh --bin build/imit/src/app --out scratch/smoke_out --work scratch/smoke_work --smoke \
    --stages "oracle starts data train val test report"
```

## 9. Known limits (stated in advance)

* The labels are optimal against P5's support. A policy that imitates them perfectly is guaranteed
  to catch P5 within `T_p5`; nothing is claimed against other evaders (the P3 / P1 columns are
  descriptive).
* The on-trajectory states come from the oracle's own play. A learned policy visits other states;
  the uniform half of the data is the only coverage of those. The catch rate and the on-policy
  valid rate are the checks. In the verification run the on-policy valid rate (0.70-0.74) was far
  below the rate on labelled states (0.96-0.98 trained, 0.86-0.93 held-out), so on the full run a
  "labelled states valid, catch low" outcome on the training maps is a real possibility; section 6
  says how it is read. The data mixture is not changed in response: it is the one that was asked
  for, and whether 24 maps behave like 3 is part of what the run measures.
* Validation maps select the best.pt epoch, so validation numbers of best.pt are slightly
  optimistic; the test maps are the clean unseen measurement. The train side (last.pt) and the
  unseen side (best.pt) of a reading are different epochs of the same run; the report shows the
  exchanged combination next to it.
* The "novel" held-out on-trajectory set under-represents states close to capture (section 2);
  the threshold uses it because it is the only set that is never trained on, and the unbiased
  "all states of held-out starts" rate is printed beside it.
* Two seeds per configuration: differences between configurations are descriptive, no significance
  claims.

## 10. Changes after the code review (before any run of the experiment)

No learning result of this experiment existed when these were made. Oracle definition, labels,
data sizes, models, run matrix and the two threshold values are unchanged; the oracle statistics
were regenerated from an empty cache and are identical.

| Change | Why |
|---|---|
| Both `best.pt` and `last.pt` are evaluated; the train side of the reading uses last.pt | The validation-selected epoch is early and nearly arbitrary for the training maps (section 3), so the first row of the tree could have been triggered by the selection rule. |
| Held-out states on trained positions are kept and flagged "seen" instead of dropped; three held-out sets are reported; "both kinds" = unweighted mean of the two kinds | Dropping removed 30-50% of the held-out on-trajectory states, mostly near capture, and left the train side with another mixture of kinds than the unseen side (section 2). |
| The threshold justification is stated as an assumption; the case "valid ok, catch not ok" has its own reading; the on-policy valid rate is measured | Models with 0.96-0.99 valid rate on labelled states caught P5 in about half of the episodes on their own training maps (section 6). |
| The label rule is applied to exact counts | The fractions in the TSV files are rounded to 6 decimals. No effect on the outcome. |
| One more exact test of the tables on a borderless map | The hand maps of the brute-force test were all bordered. No defect found. |
| Runner: `xargs -r`, `STAMP` files, `--smoke` refuses the registered directories, `train.txt` required before evaluation, the oracle reference row uses the same start limit | Re-running a finished stage failed; a smoke run's small state sets and 2-epoch models could have been taken for the registered ones; in smoke runs the oracle row was on other starts than the models. |
| Wording about T_all and about `arena_pillars` (here, `ORACLE.md`, research log entry 19) | "Not forced" under T_all is about deterministic guarantees against a worst-case evader; `arena_pillars` is forced from every start but too slowly. |
