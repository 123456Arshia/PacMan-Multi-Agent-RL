# Conditional flow matching for two-agent pursuit

[Protocol](../../results/flow/PROTOCOL.md) · [Phase 2 comparison](../../results/phase2/REPORT.md)

## Flow matching compared with quantile regression

### Primary comparison with imitation initialization

Flow matching captured P5 in **59.71%** of episodes and QR-DQN in **62.24%**. The paired difference was -2.53 percentage points (SD 5.69). Flow matching led on 5 of 12 maps and in 3 of 10 seeds.

### Random initialization

Flow matching captured P5 in **40.99%** of episodes and QR-DQN in **49.03%**. The paired difference was -8.05 percentage points (SD 16.33). Flow matching led on 0 of 12 maps and in 3 of 10 seeds.

## Capture and action quality

All learned methods use a GNN on the graph of joint moves. The comparison reuses the 12 layouts and 2,400 starts from Phase 2. Each training seed faced the same 200 starts per map against P5 with a 100-step limit. These results describe a previously studied benchmark.

| Controller | Captures | Rate | Seed SD (pp) | vs G4 (pp) | Optimal in play |
|---|---:|---:|---:|---:|---:|
| Imitation | 15,910 / 24,000 | 66.29% | 1.74 | +45.79 | 80.83% |
| Double DQN | 11,893 / 24,000 | 49.55% | 4.45 | +29.05 | 65.55% |
| QR-DQN | 11,768 / 24,000 | 49.03% | 3.65 | +28.53 | 66.02% |
| Flow | 9,837 / 24,000 | 40.99% | 14.82 | +20.49 | 65.91% |
| Warm Double DQN | 14,458 / 24,000 | 60.24% | 3.33 | +39.74 | 70.05% |
| Warm QR-DQN | 14,937 / 24,000 | 62.24% | 5.24 | +41.74 | 69.90% |
| Warm flow | 14,330 / 24,000 | 59.71% | 5.47 | +39.21 | 69.24% |
| Scripted G4 | 492 / 2,400 | 20.50% | — | — | — |

Each learned rate pools ten training seeds. SD is the sample standard deviation across those seeds. G4 has one replay. In-play optimality weights each decision equally and accepts any move pair minimizing the worst-case time to capture against P5.

## Paired outcomes

The difference is the flow controller's capture rate minus the reference rate, in percentage points. Gains and losses count changed outcomes for the same layout, seed and start. The paired SD uses the ten seed-level differences. The paired CSV also reports exploratory 95% Student t intervals on these differences, with nine degrees of freedom. They condition on the fixed maps and starts and assume independent seeds.

| Controller | Reference | Difference | SD | Seeds ahead | Maps ahead | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|---:|
| Flow | Double DQN | -8.57 | 15.35 | 2/10 | 1/12 | 2,270 | 4,326 |
| Flow | QR-DQN | -8.05 | 16.33 | 3/10 | 0/12 | 2,269 | 4,200 |
| Flow | Imitation | -25.30 | 15.02 | 0/10 | 1/12 | 1,748 | 7,821 |
| Warm flow | Warm Double DQN | -0.53 | 5.54 | 5/10 | 5/12 | 2,703 | 2,831 |
| Warm flow | Warm QR-DQN | -2.53 | 5.69 | 3/10 | 5/12 | 2,410 | 3,017 |
| Warm flow | Imitation | -6.58 | 4.75 | 1/10 | 3/12 | 3,116 | 4,696 |
| Warm flow | Flow | +18.72 | 14.77 | 10/10 | 12/12 | 6,239 | 1,746 |

Warm models receive supervised imitation pretraining. The imitation policy uses a repeat penalty while RL policies act greedily. Differences from imitation combine both the learning objective and this change to the decision rule. Capture alone cannot establish how well a model estimates the return distribution.

## Capture by layout family

Each family has four maps with two bordered and two wrapping layouts. Each learned rate uses 8,000 episodes from 800 starts.

| Controller | Maze | Rooms | Open |
|---|---:|---:|---:|
| Imitation | 50.30% | 76.36% | 72.21% |
| Double DQN | 56.93% | 48.36% | 43.38% |
| QR-DQN | 52.14% | 49.05% | 45.91% |
| Flow | 38.21% | 45.25% | 39.50% |
| Warm Double DQN | 65.74% | 62.44% | 52.55% |
| Warm QR-DQN | 70.18% | 63.14% | 53.40% |
| Warm flow | 63.75% | 64.78% | 50.60% |
| Scripted G4 | 4.63% | 17.63% | 39.25% |

The comparison checks the input hashes, G4 captures and steps, episode coverage, and each start's oracle time against the Phase 2 archive.

[Summary](summary.csv) · [Maps](by_map.csv) · [Families](by_family.csv) · [Seeds](by_seed.csv) · [Maps by seed](by_map_seed.csv) · [Pairs](paired.csv) · [Paired seeds](paired_by_seed.csv)
