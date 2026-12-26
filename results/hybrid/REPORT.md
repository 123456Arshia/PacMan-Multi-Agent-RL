# Comparing three imitation-initialized graph policies

[Training protocol](../../results/hybrid/PROTOCOL.md) · [Test layouts](../../maps/hybrid/README.md)

Hybrid captured P5 in **20.32%** of episodes. QR-DQN reached **53.57%** and flow matching reached **51.47%**. All three controllers faced the same 200 starts per layout on 12 new maps, with a 100-step limit. Each of ten training seeds reused all 2,400 starts.

All three GNNs start from the same imitation teacher within each seed. Hybrid estimates the probability of capture and the time to capture conditional on success. Its output capacity, imitation scaling and treatment of rewards also differ from the two controls. The comparison measures the combined effect of those choices.

## Capture and decision quality

| Controller | Captures | Rate | Seed SD (pp) | vs G4 (pp) | Optimal in play |
|---|---:|---:|---:|---:|---:|
| Hybrid | 4,878 / 24,000 | 20.32% | 8.24 | +10.70 | 61.35% |
| QR-DQN | 12,857 / 24,000 | 53.57% | 3.15 | +43.95 | 68.19% |
| Flow matching | 12,353 / 24,000 | 51.47% | 6.26 | +41.85 | 67.44% |
| Scripted G4 | 231 / 2,400 | 9.62% | — | — | — |

SD measures variation across training seeds. Scripted G4 has one replay. In-play optimality pools all decisions and accepts any pair minimizing the worst-case time to capture against P5. Each controller visits its own sequence of states.

## Paired changes in capture rate

| Controller − reference | Change (pp) | 95% interval (pp) | Seeds ahead | Maps ahead | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid − QR-DQN | -33.25 | [-39.46, -27.04] | 0/10 | 0/12 | 1,029 | 9,008 |
| Hybrid − Flow matching | -31.15 | [-38.95, -23.34] | 0/10 | 0/12 | 989 | 8,464 |
| QR-DQN − Flow matching | +2.10 | [-2.42, +6.62] | 6/10 | 9/12 | 3,310 | 2,806 |

Gains and losses count changed outcomes at the same seed, map and start. The two-sided Student t intervals use ten paired seed differences (nine degrees of freedom). They assume independent seeds with approximately normal differences, condition on the fixed test layouts and starts, and make no adjustment for multiple comparisons.

## Capture by layout family

| Controller | Maze | Rooms | Open |
|---|---:|---:|---:|
| Hybrid | 8.15% | 25.79% | 27.04% |
| QR-DQN | 59.51% | 54.20% | 47.00% |
| Flow matching | 55.15% | 52.08% | 47.19% |
| Scripted G4 | 3.25% | 11.88% | 13.75% |

Each family contains two bordered and two wrapping maps and contributes 8,000 episodes per learned policy.

## Return forecasts for the first action

| Controller | Predicted mean | Observed mean | CRPS | Point MAE | Outside [0, 1] | Positive gap |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid | 0.3611 | 0.1274 | 0.1886 | 0.3393 | 0.00% | 0.00% |
| QR-DQN | 0.4663 | 0.3281 | 0.2997 | 0.3071 | 0.01% | 23.27% |
| Flow matching | 0.4694 | 0.3174 | 0.2462 | 0.3117 | 0.52% | 28.33% |

Timeouts return zero. Captures on step k return 0.99 raised to the power k − 1. Hybrid assigns probabilities to timeout and each of the 100 possible capture steps. Probabilities must sum to one within 0.00001 and are normalized within that tolerance. QR-DQN and flow matching each contribute 16 equally weighted return particles. All values are on the original reward scale and scored without clipping.

The continuous ranked probability score (CRPS) integrates squared error between the forecast and observed cumulative distributions. Point MAE is the mean absolute error of the predicted mean. Lower values are better. The support columns give the mean forecast mass outside [0, 1] and strictly between zero and 0.99^99, the smallest positive return. The two checks cover only those regions. Hybrid excludes both by construction. Each controller generates its own outcomes, which limits comparisons of calibration between policies. The forecast CSVs express support mass as fractions and report the point MAE minus CRPS as a comparison with predicting only the mean.

[Summary](summary.csv) · [Seeds](by_seed.csv) · [Maps](by_map.csv) · [Map by seed](by_map_seed.csv) · [Families](by_family.csv) · [Pairs](paired.csv) · [Paired seeds](paired_by_seed.csv) · [Forecasts](forecasts_summary.csv) · [Forecasts by seed](forecasts_by_seed.csv)
