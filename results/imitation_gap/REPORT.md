# Why better moves still left most pursuits unfinished

[Original protocol](../imit/PROTOCOL.md) · [Original report](../imit/REPORT.md) · [By policy](summary.csv) · [By seed](by_seed.csv) · [By map and seed](by_map.csv)

**The improved shared policy captured P5 in 7.64% of episodes, 9.93 percentage points behind the scripted G4 team.** Changing the input improved fixed-state decisions on all 15 qualifying maps. The average capture rate rose on 12 maps, stayed flat on two and fell on one. The size of the gain depended heavily on the layout.

This is an exploratory reanalysis of the archived experiment at repository revision `a7efe9c`. It uses the original validation-selected checkpoints' evaluation tables. No new training or game evaluations enter the results.

## Three ways to measure the same policy

An optimal joint action is a pair of ghost moves that minimises the worst-case remaining capture time against the moves available to the scripted minimax evader P5. Several pairs can qualify.

- **Fixed states** measure the fraction of optimal decisions on an equal mix of oracle trajectories and uniformly sampled states.
- **In play** measures the fraction of optimal decisions on the states a policy actually visited against P5. Longer episodes contribute more decisions.
- **Capture** measures whether the ghosts caught P5 within 100 moves. Each start counts once per policy run.

| Ghost policy | Fixed states | In play | Captures | Capture rate | Seed 0 | Seed 1 |
|---|---:|---:|---:|---:|---:|---:|
| Shared, original board | 47.76% | 44.07% | 153 / 15,000 | 1.02% | 0.49% | 1.55% |
| Shared, ghost-centred | 59.85% | 52.63% | 896 / 15,000 | 5.97% | 5.87% | 6.08% |
| **Shared, centred + distance** | **66.20%** | **55.44%** | **1,146 / 15,000** | **7.64%** | **6.68%** | **8.60%** |
| Joint, original board | 51.25% | 45.22% | 329 / 15,000 | 2.19% | 2.51% | 1.88% |
| Joint, ghost-centred | 60.27% | 52.87% | 1,248 / 15,000 | 8.32% | 7.77% | 8.87% |
| Joint, centred + distance | 65.45% | 56.05% | 1,763 / 15,000 | 11.75% | 10.16% | 13.35% |
| Scripted G4 | — | 66.14% | 1,318 / 7,500 | 17.57% | — | — |
| Oracle | — | — | 7,500 / 7,500 | 100.00% | — | — |

Dashes mark unavailable or inapplicable measurements. Each reference team played the 7,500 starts once. Each learned configuration played them twice, once per training seed.

**The choice of metric changes the ranking.** The shared network chooses each ghost's move separately. The joint network chooses both moves together. With identical input features, the joint model scored 0.75 points lower on fixed states but captured P5 4.11 points more often. Both seeds show that reversal. The evidence supports tracking capture directly alongside action accuracy. Two runs per model leave the reliability of the advantage open.

## Which layouts drive the result?

For the shared model with distance inputs, the sample standard deviation of capture was **1.36 percentage points across two seeds** and **8.84 points across the 15 map means**. These describe different sources of variation. The seed estimate has only one degree of freedom.

On `open_nb_s3001`, seed 0 chose optimal moves in 82.15% of fixed states and seed 1 in 81.55%. Even in play, seed 0 scored higher (72.18% versus 69.17%). Yet seed 1 captured P5 on **208 starts versus 87**. This single map contributed 121 of the net 144 additional captures by seed 1. As a sensitivity check, omitting it shrinks the difference from 1.92 to 0.33 points (414 versus 437 captures in 7,000 episodes each). All 15 maps remain in the primary result.

### Shared model with distance inputs vs G4

Rows are ordered by mean capture. The final column subtracts G4's capture rate from the learned model's two-seed mean, in percentage points. Fixed-state rates pool 8,000 evaluations per map. Each seed and G4 use the same 500 starts per map.

| Layout | Fixed states | In play | Capture 0 | Capture 1 | Mean capture | G4 | Gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `open_nb_s3001` | 81.85% | 70.75% | 17.4% | 41.6% | 29.5% | 58.8% | −29.3 |
| `branch_a` | 55.94% | 40.84% | 23.6% | 15.8% | 19.7% | 46.4% | −26.7 |
| `rooms_b_s3001` | 82.36% | 60.70% | 15.6% | 20.8% | 18.2% | 54.2% | −36.0 |
| `loops_b` | 64.42% | 51.03% | 5.6% | 15.0% | 10.3% | 9.2% | +1.1 |
| `branch_a_wrap` | 67.95% | 55.70% | 7.4% | 11.0% | 9.2% | 10.8% | −1.6 |
| `loops_a` | 62.16% | 51.41% | 4.8% | 13.2% | 9.0% | 8.0% | +1.0 |
| `rooms_nb_s3001` | 81.38% | 58.25% | 11.8% | 4.0% | 7.9% | 50.2% | −42.3 |
| `loops_b_wrap` | 60.20% | 61.56% | 9.4% | 3.2% | 6.3% | 3.0% | +3.3 |
| `loops_a_wrap` | 58.29% | 60.85% | 2.2% | 2.2% | 2.2% | 4.0% | −1.8 |
| `open_b_s3001` | 72.41% | 58.43% | 0.6% | 1.2% | 0.9% | 0.6% | +0.3 |
| `choke_rooms` | 65.92% | 50.35% | 1.0% | 0.4% | 0.7% | 0.0% | +0.7 |
| `maze_nb_s3001` | 63.04% | 54.70% | 0.2% | 0.6% | 0.4% | 0.8% | −0.4 |
| `maze_b_s3001` | 58.38% | 49.17% | 0.6% | 0.0% | 0.3% | 17.6% | −17.3 |
| `vendored` | 64.45% | 54.73% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 |
| `choke_rooms_wrap` | 54.25% | 54.88% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0 |

The learned team beat G4 on five maps, tied on two and trailed on eight. Its largest lead was 3.3 points. Its largest deficit was 42.3 points. Four layouts (`rooms_nb_s3001`, `rooms_b_s3001`, `open_nb_s3001` and `branch_a`) contributed 8.95 points of the overall 9.93-point deficit after equal map weighting.

## How often did failed pursuits go off the optimal path?

The improved shared policy chose 79,440 optimal actions in 120,000 fixed-state evaluations. During play it chose 799,181 in 1,441,435 decisions. That **10.76-point drop** compares different state distributions. It is consistent with difficulty on states reached during play. Long timeouts also receive more weight, so the drop alone cannot identify a cause.

The [episode summaries](../imit/episodes/) combine decisions from successful and failed pursuits. We can still bound how many suboptimal decisions occurred during timeouts. Every monitored state here had a finite oracle capture time. If a map and seed have `D` total decisions, `V` optimal decisions and `F` timeouts, exactly `100 × F` decisions belong to timeouts. At most `V` of those could be optimal, and at most `D − V` could be suboptimal.

```text
max(0, 100 × F − V) ≤ suboptimal decisions in timeouts ≤ min(100 × F, D − V)
```

Sum each bound across maps and seeds, then divide by total timeouts.

| Team | Timeouts | Mean suboptimal decisions per 100-step timeout |
|---|---:|---:|
| Shared, original board | 14,847 | 55.74–56.16 |
| Shared, centred + distance | 13,854 | 42.31–46.36 |
| Joint, centred + distance | 13,237 | 40.08–46.99 |
| G4 | 6,182 | 32.32–36.72 |

These are arithmetic bounds on the **average**, rounded to two decimals. They show frequent departures from the optimal action set over failed pursuits. They cannot locate the first error, distinguish a decisive error from a harmless delay, or establish whether the policy repeatedly visited a position. The archived learned-policy tables lack the per-step traces needed to test those explanations.

## What the evidence supports

The improved representation helped both outcomes, by **18.44 points on fixed states** and **6.62 points on capture**. The comparison with the joint policy and the seed reversal on `open_nb_s3001` both show why fixed-state accuracy alone is a poor selection rule for a pursuit task.

The most useful follow-up would compare both action heads on the same inputs and starts across at least five independent training seeds. Keep checkpoint selection on validation layouts, retain per-start outcomes, and log the first suboptimal decision, its cost in oracle steps and repeated positions. Use fresh layouts for a confirmatory test if this analysis guides model changes. The [later DAgger study](../imitm1/REPORT.md) examined additional on-policy training on familiar layouts. Its results answer a different question from transfer to these 15 layouts.

## Reproduce this analysis

From the repository root, use Python 3.8+ and the standard library.

```bash
python3 scripts/check_imitation.py
python3 -B scripts/analyze_imitation_gap.py --check
python3 -B tests/test_imitation_gap.py
```

Omit `--check` to rebuild the three CSV files in this directory. The [analysis script](../../scripts/analyze_imitation_gap.py) verifies the counts against the [original summary](../imit/summary.csv) for all six policies. The CSVs store rates as fractions. Empty cells mean that a measure is unavailable or inapplicable.

The analysis uses [exact integer eligibility counts](../imit/oracle_stats.csv) to select 15 of 18 test layouts under the original rule. It excludes `arena_pillars`, `arena_pillars_wrap` and `vendored_wrap`. It reads the [fixed-state scores](../imit/states/), P5 rows for `best.pt` only, [G4 results](../imit/episodes/refs.test.csv) and [individual oracle outcomes](../imit/oracle_rollouts/). Every map contributes 2,000 trajectory states, 2,000 uniform states and 500 starts per learned run. Reusing fixed states and starts across runs makes the comparisons paired by layout. **Only two independent training seeds** are available per learned policy, so all comparisons remain descriptive.
