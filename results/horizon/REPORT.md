# Pursuit with a 100-step horizon

[Training protocol](../../results/horizon/PROTOCOL.md) · [Test layouts](../../maps/horizon/README.md)

## Primary comparison

The primary policy, **horizon_il**, captured P5 in **62.92%** of episodes. It combines time input, a teacher KL penalty and a mask for feasible capture times. Every learned controller started from the same GNN imitation teacher within each seed.

| Reference | Capture | Change (pp) | 95% interval (pp) | Seeds ahead | Maps ahead | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original hybrid | 38.23% | +24.69 | [+17.32, +32.06] | 10/10 | 12/12 | 6,904 | 979 |
| QR-DQN | 56.74% | +6.18 | [-0.79, +13.15] | 7/10 | 8/12 | 4,317 | 2,834 |
| Flow matching | 53.87% | +9.05 | [+0.55, +17.55] | 7/10 | 9/12 | 4,819 | 2,647 |
| Time input + teacher KL | 62.50% | +0.42 | [-0.83, +1.67] | 5/10 | 9/12 | 1,130 | 1,029 |

Each difference subtracts the reference rate from the primary policy rate. Gains and losses count opposite outcomes on the same map, start and seed.

## Individual changes and combinations

The first six changes modify the original hybrid one at a time. Differences below compare each hybrid variant with that baseline. SD measures variation across training seeds.

| Policy | Design | Capture | Seed SD (pp) | Change (pp) | 95% interval (pp) |
|---|---|---:|---:|---:|---:|
| base | Original hybrid | 38.23% | 10.61 | — | — |
| clock | Time input | 38.36% | 12.90 | +0.12 | [-4.38, +4.63] |
| nstep | Five-step targets | 63.60% | 5.41 | +25.37 | [+16.42, +34.32] |
| imitate | Teacher KL penalty | 63.00% | 1.54 | +24.76 | [+17.39, +32.14] |
| priority | Prioritized replay | 42.15% | 9.17 | +3.92 | [-6.07, +13.90] |
| calibrate | Auxiliary Brier loss | 20.68% | 12.63 | -17.55 | [-29.18, -5.92] |
| mask | Feasible times only | 24.40% | 14.15 | -13.83 | [-22.24, -5.42] |
| clock_il | Time input + teacher KL | 62.50% | 1.38 | +24.27 | [+16.88, +31.65] |
| **horizon_il** | Time input + teacher KL + mask | 62.92% | 1.72 | +24.69 | [+17.32, +32.06] |
| full | All six changes | 62.29% | 2.19 | +24.05 | [+16.06, +32.05] |
| qr | QR-DQN | 56.74% | 8.64 | — | — |
| flow | Flow matching | 53.87% | 11.16 | — | — |
| G4 | Scripted G4 | 18.67% | — | — | — |

Each learned rate covers 24,000 episodes. Ten training seeds share 200 starts on each of 12 layouts. G4 has a single replay of those 2,400 starts. Exploratory two-sided Student t intervals use ten paired seed differences with nine degrees of freedom. They assume independent seeds with approximately normal differences, condition on these maps and starts, and make no adjustment for multiple comparisons.

## First-action forecasts

| Policy | Capture forecast | Actual capture | Brier | Predicted return | Observed return | CRPS | Point MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 62.76% | 38.23% | 0.2993 | 0.3620 | 0.2392 | 0.1850 | 0.3250 |
| clock | 62.72% | 38.36% | 0.2984 | 0.3622 | 0.2398 | 0.1845 | 0.3243 |
| nstep | 33.56% | 63.60% | 0.3241 | 0.1999 | 0.3878 | 0.2158 | 0.3273 |
| imitate | 86.72% | 63.00% | 0.2909 | 0.5893 | 0.3908 | 0.2189 | 0.2803 |
| priority | 63.16% | 42.15% | 0.2869 | 0.3758 | 0.2645 | 0.1838 | 0.3218 |
| calibrate | 67.63% | 20.68% | 0.3725 | 0.3862 | 0.1316 | 0.2043 | 0.3473 |
| mask | 76.89% | 24.40% | 0.4649 | 0.4332 | 0.1538 | 0.2496 | 0.3783 |
| clock_il | 86.86% | 62.50% | 0.2956 | 0.5902 | 0.3876 | 0.2212 | 0.2828 |
| horizon_il | 91.46% | 62.92% | 0.3143 | 0.6012 | 0.3905 | 0.2268 | 0.2851 |
| full | 71.96% | 62.29% | 0.2362 | 0.3864 | 0.3866 | 0.1713 | 0.2820 |
| qr | — | 56.74% | — | 0.4578 | 0.3466 | 0.2947 | 0.3021 |
| flow | — | 53.87% | — | 0.4651 | 0.3290 | 0.2425 | 0.3055 |

Hybrid forecasts assign probability to timeout and each of 100 capture steps. Probabilities are normalized within a sum tolerance of 0.00001. The Brier score averages squared errors of capture probability against binary outcomes. QR-DQN and flow matching provide 16 equally weighted return particles without an explicit capture probability.

Timeouts return zero and capture at step k returns 0.99 raised to the power k − 1. The continuous ranked probability score (CRPS) integrates squared differences between forecast and observed cumulative distributions. Point MAE averages the absolute error of the forecast mean. Lower scores are better. Each policy generates its own outcomes, which limits claims about calibration. The CSVs also give forecast mass outside [0, 1] and strictly between zero and the smallest positive return, 0.99^99, without clipping.

[Summary](summary.csv) · [Seeds](by_seed.csv) · [Maps](by_map.csv) · [Map by seed](by_map_seed.csv) · [Families](by_family.csv) · [All pairs](paired.csv) · [Paired seeds](paired_by_seed.csv) · [Forecasts](forecasts_summary.csv) · [Forecasts by seed](forecasts_by_seed.csv)
