# Learning which pair of moves closes an escape route

[Design](DESIGN.md) · [Frozen benchmark](BENCHMARK.md) · [Python and reproduction guide](../../python/README.md) · [Data by seed](by_seed.csv) · [Data by map](by_map.csv)

**The new policy caught P5 in 34.60% of episodes on the 15 original benchmark layouts.** Across five independent training runs it beat scripted G4 by **17.02 percentage points** on average. The five capture rates ranged from 32.59% to 35.95%. The mean beat G4 on 14 of 15 maps, although several wins were small.

## Benchmark results

All policies face the same minimax opponent, the same 500 starts on each layout and the same 100-step limit. The historical learned models use their validation-selected checkpoints. The graph policy uses the fixed final epoch for every seed. Each seed reuses the same 7,500 starts.

| Policy | Optimal on fixed states | Optimal in play | Captures | Capture rate |
|---|---:|---:|---:|---:|
| Shared CNN, original input | 47.76% | 44.07% | 153 / 15,000 | 1.02% |
| Shared CNN, centred + distance | 66.20% | 55.44% | 1,146 / 15,000 | 7.64% |
| Joint CNN, centred + distance | 65.45% | 56.05% | 1,763 / 15,000 | 11.75% |
| Scripted G4 | — | 66.14% | 1,318 / 7,500 | 17.57% |
| **Graph policy with repeat penalty** | **83.08%** | **70.66%** | **12,974 / 37,500** | **34.60%** |
| P5 oracle | — | — | 7,500 / 7,500 | 100.00% |

[Historical counts and denominators](../imitation_gap/REPORT.md) · [New summary](summary.csv) · [Fixed states](test_fixed.csv) · [Individual episodes](test_episodes.csv) · [G4 replay](test_g4.csv)

The graph scorer chose an optimal pair on 249,232 of 300,000 fixed-state evaluations. During full episodes, 2,142,571 of 3,032,292 decisions were optimal. The first rate is computed without history. The second includes the repeat penalty and weights longer episodes more heavily. The original study's 95% action and 90% capture targets remain unmet.

## What changed

Each legal move pair gets a score from the same 4,929-parameter network. The inputs use graph distances, how much room the evader has, which junctions it can reach first, and which legal next positions the pursuers could intercept. The scores treat the two pursuers symmetrically. The model has no preview of P5's move.

The training loss rewards probability on any optimal pair and penalises expected extra capture steps. During play, the controller lowers the score of a previously chosen pair when the same ordered positions recur within an episode. This gives it an incentive to try a different route. The policy never queries oracle labels during play.

All five networks used the same 85,997 training examples from 24 layouts, different initial weights and different minibatch orders. The training data came from the original oracle with a smaller per-layout sampling budget. See [training losses](training.csv) and [model files](models/).

## Did the repeat penalty help?

We evaluated the same weights twice on validation layouts. Only the repeat penalty changed. Every seed improved overall.

| Training seed | Validation, greedy | Validation, repeat penalty | Benchmark, repeat penalty |
|---|---:|---:|---:|
| 0 | 19.50% | 21.92% | 33.16% |
| 1 | 15.17% | 19.17% | 32.59% |
| 2 | 19.00% | 22.58% | 35.47% |
| 3 | 18.67% | 22.33% | 35.95% |
| 4 | 19.67% | 22.50% | 35.83% |
| **Mean** | **18.40%** | **21.70%** | **34.60%** |
| Sample SD across seeds | 1.85 pp | 1.44 pp | 1.60 pp |

On the [6,000 paired validation episodes](val_episodes.csv), the penalty changed 216 timeouts into captures and 18 captures into timeouts. That left **198 additional captures**, or **3.30 percentage points**. The fraction of decisions made from previously visited positions fell from 18.26% to 5.93%. Both policies have the same 85.15% history-free fixed-state accuracy. G4 achieved 9.25% on validation.

The lift was concentrated on two maps. On `open_b_s2001` the penalty added 127 captures, and on `rooms_nb_s2001` it added 63. It cost one net capture on `maze_nb_s2001`. Revisiting a position does not prove that the policy is stuck, since P5 can break a tie differently. The ablation estimates the effect on validation. We ran only the primary variant on the benchmark.

## Where the model still struggles

![Mean capture rates on the 15 layouts. G4 leads on open_nb_s3001. The graph policy has its largest advantages on loops_a and loops_b.](capture_by_layout.png)

- G4 beat the graph policy on `open_nb_s3001` by 5.16 points (58.80% versus 53.64%). On `vendored` and `choke_rooms_wrap`, the new model caught P5 just four and five times, respectively, out of 2,500 episodes per layout.
- Across the four handcrafted layouts with qualifying wrap variants, mean capture fell from **53.54%** on the original layouts to **9.43%** on their wrap variants. G4 also fell, from 15.90% to 4.45%. This exploratory comparison motivates testing how well the policy covers long routes through wrap edges.
- Across 24,526 test timeouts, the median first suboptimal move was step 7. Timeouts averaged 33.77 suboptimal moves. In 10,469 timeouts (42.7%), the team never revisited an ordered position. A penalty for exact repetitions cannot address these cases. Even among successful episodes, 7,807 contained at least one suboptimal move.

## Interpretation and checks

The new result is a retrospective comparison on the original benchmark. These layouts were excluded from learning and the new weights and decision rule were frozen before benchmarking. Historical results on the same maps had already informed the research direction. A separate collection of untouched layouts would provide a stronger generalisation test.

The historical policies had two training seeds, larger state sets and different training schedules. The new method changes the representation, model, loss and memory together. Only the validation comparison directly isolates the repeat penalty. The five-seed SD describes training variability on this fixed collection of layouts. The 37,500 episodes reuse the same 7,500 starts.

The simulator reproduced the archived G4 capture counts and total decision counts separately on all 21 validation and benchmark layouts. The post-episode auditor matched the oracle's time and optimal-action masks on all fixed evaluation states. Replaying the five saved networks on validation reproduced all episode and state rows byte for byte.

Run `python3 python/pursuit/report.py --check` from the repository root to recompute the summaries from the saved counts. In the episode files, `first_error` is one-based and blank when all actions were optimal. `revisits` counts repeated ordered positions within one episode. `switches` counts decisions that differed from the unpenalised highest-scoring move at the visited state.
