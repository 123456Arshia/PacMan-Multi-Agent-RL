# E3 evaluation protocol (pre-registered)

**Status.** Written on 2026-11-10, while the 12 E3 training runs were still running
(`runs/e3/`, started 09:24 UTC; at the time of writing the first four runs had validated twice,
at 50k and 100k joint steps, with validation capture 0 on all six maps). **No full-size test-map result
of any E3 policy existed when this protocol was fixed.** The test-map numbers that existed were the
scripted baselines (`results/e3_baselines/`, written with the map files), the E1 results on the E1
start sets (`results/e1/`, loops_a / loops_b / vendored / branch_a only) and the outputs of the
pipeline smoke tests (section 8), which are disclosed here in full: `--limit 5` (5 starts per map),
kept under `/tmp/claude-0/e3eval_scratch/`, never in `results/`. They evaluated the E3 run `vdn_s0` at
an intermediate checkpoint (`snap_250000.pt`, selected by validation among the snapshots then on disk;
2M joint steps are planned) on the test maps `loops_a` and `rooms_b_s3001` vs P5 and P3 (capture 0 in
every case), the E1 model `vdn_s0` on the same two maps (5/5 captures on its training map loops_a vs
P5, 4/5 vs P3; 0/5 on rooms_b_s3001; plus one 5-start loading check on rooms_b_s3001), one untrained
control (`untrained:shared:1`, capture 0) and G4 vs P3 on the same two maps; the reviewers' robustness
checks repeated these units with 3-5 starts and added E1 `vdn_s1` / `vdn_s2` on the same two maps.
With 5 starts and an early checkpoint they carry essentially no information about the final
policies, and no choice below was changed because of them. Nothing below may be changed after the test evaluation starts; any later deviation must be
listed in a "Deviations" section of the report, with the reason.

**Revision before any test evaluation (2026-11-10, after a three-reviewer check of this file and the
scripts).** Changes: crashed runs are detected and kept (section 1); evaluation refuses to start while
training is running (section 8); the minimum detectable differences are also reported at the
Holm-adjusted level, the "fragile" flag uses the Holm-adjusted permutation p, and a zero-variance rule
was added (section 6); every E1 aggregate excludes loops_a / loops_a_wrap (sections 5-6); smoke tests
use a separate unit tree, and the output tables always cover all policies, maps and opponents
(sections 7-8). No decision rule, test, metric or threshold for the E3 results was changed.

Implementation: `scripts/eval_e3.py` (evaluation) and `scripts/analyze_e3.py` (statistics, writes
`results/e3/REPORT_STATS.md`). Both run with `python3 -I` and the standard library only, and both are
deterministic. Design of the maps, splits and baseline selection: `maps/e3/README.md`,
`results/e3_baselines/SELECTED.md`. Conventions inherited from E1: `docs/EXPERIMENT_PLAN.md` 6.4-6.5,
`scripts/eval_e1.py`, `scripts/analyze_e1.py`.

## 0. Facts checked before writing this (2026-11-10)

| Question | Answer (source) |
|---|---|
| What is `capture_rate` in `runs/e3/*/val.csv`? | The **unweighted mean of the six per-map capture rates** (`capture_L1..L6`); `rmst` is likewise the mean of the six per-map RMSTs. `median_T` and `cycle_frac` are pooled over all 1,200 episodes. Every map has 200 starts, so mean and pooled capture coincide. (`src/rl/trainer.cpp`, validation block.) Validation uses eps 0 (`val_eps=0`) and eval-ties seed 0 (`eval_seed=0`), exactly as `pm_eval --seed 0`. |
| How does `pm_eval --map` resolve? | A value containing `/` or ending in `.txt` is a path (relative paths that do not exist from the cwd are taken relative to the source dir); a bare name `X` means `maps/X.txt`. The E3 maps live in `maps/e3/{val,test}/` and `maps/test_borderless/`, so **the scripts always pass the path from `test_set.txt` / `val_set.txt`**. (`src/rl/trainer.cpp: map_file`.) |
| Where does P5 come from? | `pm_eval` rebuilds the P5 forced-time table on every call (`--threads` threads) and checks it against `<golden-dir>/p5_<map name>.txt`, where the map name is the file stem. All 48 golden files are in `configs/` (`p5_maze_b_s3001.txt`, `p5_loops_a_wrap.txt`, ...). The table is rebuilt per call, so **each (policy, map, opponent) is one `pm_eval` call with every eps value of that unit in `--eps`**; this amortises the build (up to ~2.5 min for `arena_pillars_wrap` on one thread). P3 needs no table. |
| E1 models | `results/e1/selection.csv`: columns `run,arm,seed,status,joint_step,val_capture_eps0,snapshot` (30 runs, 10 seeds x 3 arms, all `OK`). The E1-validated eps of each run is the `eps` of its `c1_loops_a_P5` row with `validated_eps=1` in `results/e1/eval_summary.csv` (recorded for all 30; 19 have eps 0, 11 have 0.05-0.2). An E1 snapshot loads and runs in the current `build/final/src/app/pm_eval` (checked: `runs/e1/vdn_s0/snap_1000000.pt` on `rooms_b_s3001`, `--limit 5`). |
| Can the G4 eps 0 test numbers be reused? | Yes for vs P5. For all 18 test maps, the `starts_sha256` of the `G4, eps 0` row in `results/e3_baselines/test_<map>.csv` equals the sha256 of the start file listed in `maps/e3/test_set.txt`, with `H=100`, `seed=0`, `starts=500`, `opp=P5`. `pm_baselines` and `pm_eval` draw the same eval-ties streams (`src/app/pm_eval.cpp` header). Reuse is additionally **verified at evaluation time** (section 4). vs P3 has no stored result and is run. |

## 1. Policies

| Kind | Policies | Label | Spec |
|---|---|---|---|
| `learned` | the 12 E3 runs, 3 arms (vdn, shared, independent) x 4 seeds (0-3) | `<arm>_s<seed>` | `snapshot:<selected snapshot>` |
| `scripted` | G4 eps 0, the validation-selected baseline (`results/e3_baselines/SELECTED.md`) | `G4_eps0` | `heuristic:G4:0` |
| `untrained` | untrained networks, 3 arms x init seeds {0, 1} | `untrained_<arm>_s<s>` | `untrained:<arm>:<s>` |
| `e1` | the 30 E1 models at their E1-selected checkpoint | `e1_<arm>_s<seed>` | `snapshot:<results/e1/selection.csv snapshot>` |

**Which E3 runs are evaluated.** Every run directory with a `val.csv` and at least one snapshot on
disk whose training has ended: `run.txt` status `OK` or a failure status (`FAILED_divergence`), **or**
`run.txt` still `RUNNING` with no live `pm_train` process writing to that directory. `pm_train` writes
`status=RUNNING` at start and rewrites `run.txt` only on a normal return (`src/rl/trainer.cpp`), so a run
that threw or was killed keeps `RUNNING`; such a run gets status `CRASHED_exit<code>` (code from
`runs/e3/exit_codes.txt` / `ALL_DONE`, written by `scripts/run_queue.sh`) or `CRASHED_no_process`, and is
evaluated like any other failed run (checkpoint selection over the snapshots on disk; the status is
recorded in `selection.csv` and listed in the report). Failed/diverged/crashed runs are **not**
dropped: the seed is the unit of inference and dropping failures would bias the arm mean. A run with
no directory, or with no validation row whose snapshot exists, is reported as missing, never
imputed. Liveness is read from `/proc` (command line `pm_train ... out_dir=<dir>`); the evaluation never
signals a process.

## 2. Checkpoint selection (E3 runs; validation only)

From `val.csv`, among rows whose `snapshot` file exists on disk: the highest `capture_rate` (the mean
over the six validation maps, eps 0), ties broken by the lower `rmst` (mean over maps), then by the
earlier `joint_step`. Recorded in `results/e3/selection.csv` with the six per-map validation rates.

**Consistency check (not a selection input).** The eps-0 validation evaluation in step 3 re-runs the
selected snapshot on the same six start files with the same seed, so it must reproduce the trainer's
`val_detail.csv` rates at that step. The result is recorded in `selection.csv` (`val_reproduced`) and
any mismatch is reported.

## 3. Evaluation epsilon (validation only)

For every `learned` and `untrained` policy: `pm_eval` on each of the six validation maps
(`maps/e3/val_set.txt`, 200 starts each) vs P5 with eps grid **{0, 0.05, 0.1, 0.2, 0.3}**. The validated
eps is the one with the **highest mean capture over the six maps**; ties go to the **smaller eps**.

* **Untrained controls get the same eps validation as the learned policies** (symmetry, plan 6.5; an
  untrained net at eps 0 is often a deterministic cycle, and an eps that breaks cycles is the fair
  control for "did training add anything beyond noise").
* **G4** keeps eps 0, which was itself chosen on validation over a larger grid
  ({0, ..., 0.5}, `SELECTED.md`).
* **E1 models** keep the eps that E1 validated (on loops_a). They are **not** re-validated on the E3
  validation maps: the question is what the E1 models, as frozen by E1's own protocol, do on these maps.
  The asymmetry (E3 eps tuned on generated maps; E1 eps tuned on loops_a) is disclosed, and the eps-0
  comparison, which is symmetric, is reported as a sensitivity check.
* The same validated eps is used vs P3 (no validation vs P3 exists; P3 is a secondary condition).
* The eps is always chosen from all six validation maps. Only a smoke test (`--limit`) may fall back to
  a *provisional* eps from the validation maps whose (limited) units exist; it is marked `provisional`
  in `eps_selection.csv` and the report is then flagged partial.
* Every test result is reported **at the validated eps (headline) and at eps 0**.

## 4. Test conditions

All 18 maps of `maps/e3/test_set.txt`, 500 starts each (the start file listed there), H = 100, eval-ties
seed 0, `--threads 1`, k = 2.

| Condition | Opponent | Role |
|---|---|---|
| primary | **P5** (minimax evader) | headline and all tests in section 6 |
| secondary | **P3** | opponent generalisation (training mix contained P3 at 25%); descriptive |

**Map groups** (group of a map is fixed by its file):

| Group | Maps | n |
|---|---|---|
| `in_family` | `maze_b_s3001`, `maze_nb_s3001`, `rooms_b_s3001`, `rooms_nb_s3001`, `open_b_s3001`, `open_nb_s3001` | 6 |
| `handcrafted` | `loops_a`, `loops_b`, `branch_a`, `vendored`, `arena_pillars`, `choke_rooms` (bordered) | 6 |
| `borderless` | `loops_a_wrap`, `loops_b_wrap`, `branch_a_wrap`, `arena_pillars_wrap`, `choke_rooms_wrap` | 5 |
| `vendored_wrap` | `vendored_wrap`: **infeasible** for P5 (only 12.2% of protocol-R starts forced) | 1 |

* **Headline of a policy** = the unweighted mean capture rate over the **17 feasible maps** vs P5, at
  the validated eps. Group means are unweighted means over the group's maps. `vendored_wrap` is never
  part of a headline or group mean; it is reported alone, descriptively, in every table that lists maps.
* **E3-vs-E1 mean**: loops_a was E1's training map and loops_a_wrap is its borderless copy, so the
  E3-vs-E1 comparison uses the **15 feasible maps other than loops_a and loops_a_wrap** (the brief said
  "16"; 17 - 2 = 15, and both maps are excluded as instructed). loops_a and loops_a_wrap are reported
  separately for both experiments.
* **Bordered vs borderless contrast** (descriptive): per seed, mean over the 9 bordered feasible maps
  (3 generated `_b_` + 6 handcrafted) minus mean over the 8 borderless feasible maps (3 generated `_nb_`
  + 5 wrap). Also the matched contrast over the 5 handcrafted pairs (map minus its `_wrap`, vendored
  excluded because vendored_wrap is infeasible).

**Reuse of G4 vs P5.** The `G4, eps 0` rows of `results/e3_baselines/test_<map>.csv` are reused when
their `starts_sha256` equals the sha256 of the start file in `test_set.txt` and `H = 100`, `seed = 0`,
`starts = 500`, `opp = P5` (all 18 match today). Before reuse, `eval_e3.py` re-runs `heuristic:G4:0`
with `pm_eval` on two cheap maps (`loops_a`, `rooms_b_s3001`, 500 starts) and requires the capture rate
and RMST to match the stored rows exactly (to their printed precision); if either differs, G4 vs P5 is
re-run with `pm_eval` on all 18 maps instead (this is automatic and logged). G4 vs P3 is always run.

**Per-episode CSVs** are kept only for the primary condition (test maps, P5) at the validated eps:
`results/e3/episodes/<label>__<map>.csv`. Reused G4 rows have no per-episode file.

## 5. Definitions fixed before results

* **A seed "learned"** if its headline (17 feasible maps, P5, validated eps) exceeds the **maximum
  headline over the 6 untrained controls (at their validated eps) by more than 0.05**. Reason: 17 x 500
  episodes give a binomial SE of the headline of at most 0.0055, so 0.05 is ~9 SE above the best noise
  policy. The count of learned seeds is reported per arm (and, for context, for E1 on the same rule).
  A seed "beats G4" if its headline exceeds G4's headline (descriptive count). The E1 context count
  is computed **without E1's training map**: an E1 (and, for parity, E3) seed counts if its 15-map mean
  (feasible maps minus loops_a and loops_a_wrap) exceeds the maximum 15-map mean of the 6 untrained
  controls by more than 0.05 (otherwise an E1 seed could pass on loops_a alone).
* **Unit of inference: the training seed.** Episodes of one checkpoint are never treated as independent
  replicates. Arm estimate = mean over seeds; SD; all per-seed values are printed.

## 6. Statistics (`scripts/analyze_e3.py`)

**Intervals for an arm mean** (n = 4): 95% BCa bootstrap over seeds, as in E1, computed on the **exact
bootstrap distribution** (all n^n = 256 equally likely resamples for n = 4; Monte Carlo with B = 20,000,
seed 20261110, when n^n > 50,000, e.g. the E1 arms with n = 10). If BCa degenerates (all seeds equal,
zero jackknife variance, or an adjusted level outside [0.001, 0.999]) the **percentile** interval is
used and marked. A Student-t interval (df = n - 1) is printed next to it, because bootstrap intervals
under-cover at n = 4 (the bootstrap variance of a mean is (n-1)/n of the unbiased one, and the
distribution is discrete).

**Hypothesis family** (Holm-corrected as one family of 9, family-wise alpha 0.05; metric: headline at
the validated eps, except (c)):

| | Comparison | n | Test |
|---|---|---|---|
| (a) | each arm vs G4 eps 0 (3 tests) | 4 seeds vs a fixed number (G4 headline) | one-sample t on the seed-level differences (df = 3) |
| (b) | VDN vs Shared, VDN vs Independent, Shared vs Independent | 4 vs 4 | Welch t |
| (c) | each E3 arm vs the same arm in E1, on the 15-map mean | 4 vs 10, unpaired | Welch t |

* **Zero variance.** If the seed-level values entering a comparison have zero variance (e.g. all four
  seeds of an arm capture exactly 0, so the differences from G4 are all equal), the t statistic is
  undefined: p_t, the t interval and the MDDs are reported as "n/a", the row is labelled "degenerate
  (zero variance)", and the test enters the Holm family with its **exact permutation p** instead of p_t
  (so a degenerate (a) test can never be "detected": its smallest sign-flip p is 0.125).
* **Primary p-value: the t-test.** Reason: at n = 4 the bootstrap p-value (E1's choice) is
  anti-conservative (a seed set with all differences positive gets p = 0), while exact permutation tests
  cannot reach significance at all for (a) (sign flips: minimum two-sided p = 2/16 = 0.125) or after
  Holm for (b) (minimum 2/70 = 0.029, times up to 9). The t-test is the plan's stated interval method for
  arm differences (6.5). Its normality assumption is doubtful if seeds are bimodal; therefore the
  **bootstrap p-value and the exact permutation p-value are printed alongside** (sign-flip for (a);
  all C(n1+n2, n1) relabellings for (b), (c)), and a conclusion that holds under the t-test but not under
  the permutation test is flagged as fragile. The permutation p-values are Holm-adjusted within the
  same family of 9 for this flag (fragile = detected and Holm-adjusted permutation p >= 0.05). For (a)
  with 4 seeds every detection is therefore fragile; this is stated in the report.
* Each comparison prints: difference of means, 95% percentile bootstrap interval (seeds resampled
  independently per group; the G4 number is treated as fixed, its own binomial SE, at most 0.0055, is
  printed), 95% Welch/one-sample t interval, p_t, Holm-adjusted p, p_boot, p_perm, Holm-adjusted p_perm.
* **Decision rule.** "Difference detected" iff Holm-adjusted p_t < 0.05 **and** |difference| >= 0.05
  (E1's minimum effect). Otherwise "no detectable difference", always stated with the **minimum
  detectable difference** (MDD): the plan's formula 2.97 x SD_pooled x sqrt(2/n) (two-sample, n = the
  smaller group) or 2.97 x SD x sqrt(1/n) (one-sample), both at unadjusted alpha = 0.05, and the
  t-based version (t_{1-alpha/2,df} + t_{0.80,df}) x SE, printed **twice**: at alpha = 0.05 (unadjusted,
  a lower bound) and at alpha/m = 0.05/9 (the first Holm step). Holm tests the smallest p at alpha/m and
  the largest at alpha, so the MDD a given test actually needs lies between the two. Expected scale,
  with E1's between-seed SD of 0.25-0.43 (t-based, 80% power): (a) one-sample, n = 4: 0.52-0.89
  unadjusted, **1.02-1.76 at the first Holm step**; (b) 4 vs 4 (df ~ 6): 0.59-1.02 unadjusted,
  0.91-1.56 at the first Holm step; (c) 4 vs 10 (df ~ 5.6): 0.50-0.87 unadjusted, 0.78-1.34 at the first
  Holm step. An MDD above 1 exceeds the range of a capture rate: at that SD, unless the seeds of an arm
  agree much more closely than in E1, essentially **no difference is detectable** after Holm. This is a
  property of the design (4 seeds), not of the result.

**Incomplete data.** A per-seed mean over a map set (headline, group, 15-map, contrast) is used only if
every map of the set has a result for that policy; otherwise that seed is excluded from every aggregate
and test, and listed under "Incomplete per-policy means" in the report (a failed `pm_eval` unit must not
silently shrink a mean). The number of missing evaluation units is in `manifest.txt` and in the
report's data status. Missing runs are listed and the arm statistics use the seeds that exist; if a
test cannot be computed (n < 2), Holm uses the number of tests that could be. Only a smoke test
(`--limit`, or a provisional eps) is flagged partial; it relaxes this rule, and its report is headed
"PARTIAL EVALUATION ... NOT results". `--maps` / `--opps` restrict only which units an invocation
runs; the tables are always assembled over every map and both opponents.

**E1 aggregates never include E1's training map.** Every number that summarises an E1 model over several
maps — the 15-map mean (test (c) and the reference table, validated eps and eps 0), the group means
(handcrafted without loops_a: 5 maps; borderless without loops_a_wrap: 4 maps; in_family unchanged), the
vs-P3 mean, the learned-seed count and the pooled cooperation measures — is computed without loops_a and
loops_a_wrap, and labelled so. Those two maps appear for E1 only per map (labelled "E1 training map")
and in their own section.

**Descriptive (no significance claims, 95% intervals only):** per group (in_family / handcrafted /
borderless) per arm; per-map table (arm means, G4, untrained mean, E1 arm means); vendored_wrap alone;
bordered-vs-borderless contrasts; vs P3 (headline over the 17 feasible maps, groups, per map) for E3
arms, G4 and untrained, and the 15-map mean for E1; eps-0 results for everything, including the three comparison families
recomputed at eps 0 (sensitivity, not Holm-corrected); loops_a and loops_a_wrap for E3 vs E1; the
learned-seed counts; cooperation measures (interception, sandwich, bunching) pooled per arm from the
per-episode files.

## 7. Outputs

| File | Content |
|---|---|
| `results/e3/selection.csv` | per E3 run: status, selected step and snapshot, val capture/RMST (mean and per map), snapshots considered, validated eps and its mean val capture, `val_reproduced` |
| `results/e3/eps_selection.csv` | per policy: mean val capture at each eps of the grid, the chosen eps (or its source for G4 / E1) |
| `results/e3/eval_summary.csv` | one row per (policy, phase, map, opp, eps): `policy, kind, arm, seed, phase, map, group, opp, eps, validated_eps, is_validated, capture_rate, rmst, median_T, starts, captures, timeouts, cycle_frac, interceptions, sandwiches, bunching, checkpoint, source, starts_sha256` (`phase` is `val`, `test` or `verify`; `source` is `pm_eval` or `e3_baselines`) |
| `results/e3/episodes/` | per-episode CSVs, primary condition at validated eps |
| `results/e3/units/` | the raw `pm_eval` summary of every unit (the resumable state); a `--limit N` smoke test writes `units_limitN/` and `episodes_limitN/` instead and is refused in `results/e3` |
| `results/e3/manifest.txt` | binary sha256, git commit, script sha256s, arguments, training-guard state, provisional eps, expected and missing units (per policy), G4 reuse verification |
| `results/e3/REPORT_STATS.md`, `results/e3/analysis.csv` | tables and tests (`analyze_e3.py`) |

## 8. Cost and commands

Episodes (one per start per eps value):

| Policy | Validation | Test vs P5 | Test vs P3 | Total |
|---|---|---|---|---|
| E3 run (x12) | 6 x 200 x 5 = 6,000 | 18 x 500 x 1-2 = 9,000-18,000 | 9,000-18,000 | 24,000-42,000 |
| untrained (x6) | 6,000 | 9,000-18,000 | 9,000-18,000 | 24,000-42,000 |
| E1 (x30; 19 at eps 0, 11 not) | - | 9,000 or 18,000 | 9,000 or 18,000 | 738,000 in all |
| G4 | - | reused (+1,000 verification) | 9,000 | 10,000 |

Total at most ~1.5 million episodes plus 18 x 6 validation-map and 49 x 18 test-map P5 table builds
(about 6 min of one core per policy for the 18 test maps, dominated by arena_pillars_wrap and
choke_rooms_wrap). At ~22 ms per 100-step episode on one core (training-time validation: 1,200
episodes in <= 27 s) this is ~9 h of episodes plus ~5 h of table builds on one core, i.e. **about 3.5-5 h
wall with `--jobs 4`** on the 4-vCPU machine once training has finished. Units are scheduled
longest-first (P5 on the large maps first). The run is resumable: rerunning the same command skips every
unit whose summary is complete (right policy/checkpoint, eps set, start count and start-file hash).

Commands (only after all 12 training runs have finished). `eval_e3.py` enforces this: without
`--allow-running` it refuses to start while a live `pm_train` writes under `runs/e3`, or while
`runs/e3/ALL_DONE` is missing and not all 12 run directories exist:

```bash
python3 -I scripts/eval_e3.py --jobs 4 2>&1 | tee results/e3/eval_log.txt
python3 -I scripts/analyze_e3.py
```

Useful options (they restrict which units an invocation **runs**; the tables written afterwards always
cover every known policy, map and opponent): `--only vdn_s0[,..]` (E3 runs only: unless given
explicitly, `--e1`/`--untrained` then default to `none` and `--scripted` to `no`), `--e1 none|all|vdn_s0,..`,
`--untrained none|all|vdn_s0,..`, `--scripted yes|no`, `--maps NAME[,..]`, `--opps P5[,P3]` (unknown names
in any of these are an error), `--limit N` (first N starts; smoke tests only, separate unit tree,
refused in `results/e3`, report flagged partial), `--out DIR`, `--allow-running` (smoke tests only:
skip the training guard and evaluate live runs), `--dry-run` (list the units that would run, with a
worst-case two-eps placeholder for policies not yet validated, and a wall-time estimate; writes
nothing). Ctrl-C cancels the pending units and terminates the running `pm_eval` children; rerunning the
same command resumes. `analyze_e3.py --dir DIR` reads another output directory; it reports missing
runs, missing units, partial units and empty conditions instead of failing.

Smoke tests run on 2026-11-10 while training was running (outputs under `/tmp/claude-0/e3eval_scratch/`,
not in `results/`; one job, `--limit 5`, three cheap maps). The last one, after the revision:

```bash
python3 -I scripts/eval_e3.py --out /tmp/claude-0/e3eval_scratch/fix/out --only vdn_s0 --e1 vdn_s0 \
    --untrained shared_s1 --scripted yes --maps rooms_b_s2001,loops_a,rooms_b_s3001 --limit 5 --jobs 1 \
    --allow-running
python3 -I scripts/analyze_e3.py --dir /tmp/claude-0/e3eval_scratch/fix/out
```
