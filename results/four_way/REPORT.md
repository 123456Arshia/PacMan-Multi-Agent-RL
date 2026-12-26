# Learning to capture after a suboptimal move

[Protocol](PROTOCOL.md) · [Reproduction guide](../../python/README.md#four-method-comparison) · [Summary](summary.csv) · [By seed](by_seed.csv) · [By layout](by_map.csv) · [Layout × seed](by_map_seed.csv)

**Imitation-initialized QR-DQN achieved 46.09% capture against P5.** It caught the evader in 4,311 more episodes than graph imitation across five paired training seeds, a gain of **11.50 percentage points**. It also chose fewer oracle-optimal actions on every layout's fixed state set. The result supports using complete episodes as the primary measure of pursuit quality.

## Four methods, one simulator

Both pursuers and the evader move simultaneously. Meeting on a cell or swapping cells within 100 steps counts as a capture. Each training seed faces the same 1,200 validation starts on six maps and 7,500 benchmark starts on 15 maps. All five seeds are included. Standard deviations describe variation across training seeds on those same starts.

| Method | Validation mean ± SD | Benchmark captures | Benchmark mean ± SD | Gap over G4 |
|---|---:|---:|---:|---:|
| Imitation with a repeat penalty | 21.70 ± 1.44% | 12,974 / 37,500 | 34.60 ± 1.60% | +17.02 pp |
| Scalar Double DQN | 30.25 ± 4.24% | 14,196 / 37,500 | 37.86 ± 6.95% | +20.28 pp |
| QR-DQN from scratch | 28.43 ± 15.79% | 12,777 / 37,500 | 34.07 ± 17.23% | +16.50 pp |
| **Imitation → QR-DQN** | **35.62 ± 2.39%** | **17,285 / 37,500** | **46.09 ± 2.80%** | **+28.52 pp** |

Scripted G4 achieved 9.25% on validation and 17.57% on the benchmark (1,318 / 7,500). The [historical oracle](../graph_policy/REPORT.md) caught P5 on all 7,500 benchmark starts. The graph imitation model here is the [five-seed Python policy](../graph_policy/REPORT.md). The earlier 7.64% result belongs to a different, two-seed convolutional policy. Differences use unrounded rates.

![Five training seeds for each policy and a greedy imitation control. The warm-start policy leads on average on both splits. One scratch QR-DQN run is close to zero.](capture.png)

### How much did the starting weights matter?

| Seed | Imitation | DQN | QR-DQN | Imitation → QR-DQN | Change from QR-DQN |
|---:|---:|---:|---:|---:|---:|
| 0 | 33.16% | 28.17% | 43.69% | 50.08% | +6.39 pp |
| 1 | 32.59% | 35.29% | 39.75% | 43.53% | +3.79 pp |
| 2 | 35.47% | 38.08% | 41.39% | 45.52% | +4.13 pp |
| 3 | 35.95% | 40.68% | 3.36% | 43.64% | +40.28 pp |
| 4 | 35.83% | 47.05% | 42.17% | 47.69% | +5.52 pp |

The warm start beat all three alternatives in each benchmark seed. Compared with scratch QR-DQN it gained 6,455 captures and lost 1,947 on the same map, start and seed. The mean paired gain was 12.02 points, with a large sample SD of 15.83 points.

Seed 3 accounted for 3,021 of those 4,508 net captures (67%). Scratch QR-DQN on this seed caught only 43 of 1,536 training episodes, 7 of 1,200 validation episodes and 252 of 7,500 benchmark episodes. Its failure was already visible in [training](train_s3.csv). The cause remains open.

As a sensitivity check, removing seed 3 from **both** QR methods reduces the difference to 4.96 points (46.71% versus 41.75%). Scratch QR-DQN also overtakes scalar DQN on those four seeds (41.75% versus 37.15%). The full five-seed results remain primary. The evidence for a benefit from initialization is stronger than the evidence for a benefit from quantile learning alone.

## Why action accuracy and capture disagree

The [oracle](../imit/ORACLE.md) accepts any move pair that minimizes worst-case remaining capture time over the evader's possible choices. RL rewards discounted captures against the sampled P5 opponent. A move outside the oracle set may cost time and still leave a path to capture. Fixed-state accuracy weights each of 4,000 examples per layout equally, while in-play accuracy weights each decision equally and gives long episodes more influence. Capture gives each episode one vote.

| Benchmark policy | Optimal on fixed states | Optimal in play | Captures with only optimal actions | Captures with ≥1 deviation |
|---|---:|---:|---:|---:|
| Imitation | 83.08% | 70.66% | 5,167 | 7,807 |
| DQN | 71.42% | 59.61% | 1,667 | 12,529 |
| QR-DQN | 68.60% | 58.85% | 1,545 | 11,232 |
| Imitation → QR-DQN | 76.01% | 62.73% | 2,726 | 14,559 |

The warm-start policy converted 6,404 imitation timeouts into captures and lost 2,093 imitation captures. **6,324 of those 6,404 newly successful episodes (98.75%) contained a deviation.** This exploratory breakdown uses the first non-optimal move recorded in the [episode log](test_episodes.csv). The two policies can reach different positions from the same start. A controlled recovery experiment would restart both at the exact same state after a forced suboptimal move.

Disabling imitation's repeat penalty with identical weights gave 18.40% validation and 34.37% benchmark capture. Against that history-free control, the history-free warm-start policy gained 11.72 benchmark points. The two imitation variants share the same fixed-state predictions.

### Where the gains occurred

The warm-start controller beat imitation on 12 of 15 maps and G4 on 14 of 15. These selected examples show both directions of change. Each learned rate pools 2,500 episodes per map. [All map rates and seed SDs](by_map.csv) are available alongside [each individual run](by_map_seed.csv).

| Map | G4 | Imitation | Imitation → QR-DQN | Change from imitation |
|---|---:|---:|---:|---:|
| maze_b_s3001 | 17.60% | 54.72% | 90.68% | +35.96 pp |
| maze_nb_s3001 | 0.80% | 6.16% | 40.08% | +33.92 pp |
| loops_b | 9.20% | 59.16% | 85.64% | +26.48 pp |
| choke_rooms_wrap | 0.00% | 0.20% | 1.60% | +1.40 pp |
| rooms_b_s3001 | 54.20% | 79.76% | 77.60% | −2.16 pp |
| rooms_nb_s3001 | 50.20% | 69.04% | 60.88% | −8.16 pp |
| open_nb_s3001 | 58.80% | 53.64% | 42.36% | −11.28 pp |

## What the models learned

All four methods share 43 [handcrafted graph features](../../python/pursuit/policy.py) per move pair, including shortest paths, escape routes and how much territory the evader can reach first. A centralized neural controller scores up to 16 legal joint choices for two pursuers. It uses a multilayer perceptron on those features. The experiment leaves learned graph message passing and decentralized control for future work.

- **Imitation** fits the set of oracle-optimal moves and expected clipped regret on 85,997 training examples for eight epochs. During play, it subtracts two logits for each prior use of the same pair at the same ordered position in the episode.
- **Scalar DQN** learns a single action value with a Huber temporal-difference loss. The [Double DQN update](https://arxiv.org/abs/1509.06461) uses the online network to choose the next legal action and the target network to evaluate it. All RL methods use [dueling networks](https://arxiv.org/abs/1511.06581) with a shared state value and an advantage for each legal pair.
- **QR-DQN** estimates 16 return quantiles for each joint action using [quantile regression](https://arxiv.org/abs/1710.10044). It chooses the action with the highest mean and uses that action's entire target vector. This decision rule is risk neutral.
- **Imitation → QR-DQN** copies the corresponding imitation network into the advantage stream. Each quantile starts with the same output weights scaled by 0.025. The initial preference order follows greedy imitation. The value stream matches scratch QR-DQN at initialization. All weights then learn through interaction without any further teacher labels.

Each RL run used two passes over 24 training maps, 32 fresh starts per map per pass. All three used the same map order and starts within a seed. The simulator paid one for capture and zero otherwise. [Potential shaping](PROTOCOL.md) preserves the ordering of discounted returns at a fixed start. We used a 0.99 discount and zero bootstrap at capture and timeout. The controller does not observe the remaining horizon. Each policy used the final weights without checkpoint selection.

| RL method | Parameters | Training episodes | Transitions | Optimizer updates |
|---|---:|---:|---:|---:|
| Scalar DQN | 9,858 | 7,680 | 685,896 | 10,715 |
| QR-DQN | 10,848 | 7,680 | 696,215 | 10,876 |
| Imitation → QR-DQN | 10,848 | 7,680 | 656,537 | 10,256 |

The totals cover five seeds per row. A faster capture shortens an episode, which reduces the number of training transitions and updates. The warm start also benefits from prior supervised training. [Training totals](training.csv) · [Model weights](models/) · [Learning code](../../python/pursuit/rl.py) · [Experience collection](../../python/pursuit/rl_train.py)

### Did the predictions match the returns?

We added the initial shaping potential back to each predicted value and compared it with the realized discounted return, 0.99 raised to the power of steps minus one for a capture, or zero for a timeout. These values measure both success and speed.

| Method | Mean forecast | Mean observed | RMSE | Quantile score | Adjacent quantile crossings |
|---|---:|---:|---:|---:|---:|
| Scalar DQN | 0.364 | 0.235 | 0.327 | — | — |
| QR-DQN | 0.346 | 0.210 | 0.331 | 0.311 | 0.44% |
| Imitation → QR-DQN | 0.451 | 0.284 | 0.363 | 0.318 | 0.68% |

All three overpredicted their own realized returns on average. The [diagnostic](returns.csv) reports twice the average pinball loss across 16 midpoint quantiles and the fraction of adjacent quantile pairs in decreasing order. Each policy produces its own outcomes. Comparing calibration directly would require a shared target policy and repeated outcomes per state. Higher capture alone gives no evidence that the distribution is better calibrated.

## Scope and reproducibility

This is a retrospective pilot. Training excluded the validation and benchmark layouts, but their historical results were known. The 37,500 episodes per method reuse the same 7,500 starts across five seeds. Previous results influenced the research question. The [protocol](PROTOCOL.md) fixed the RL design and training budget before those runs. The capture decomposition, seed omission and forecast diagnostics are exploratory.

All five imitation networks retrained to identical parameter tensors on the reference CPU. Checks of all 15 RL checkpoints matched the logged interaction and update counts. Replay matched G4 captures and steps on all 21 evaluation maps and the archived imitation episodes. Reloading the saved models reproduced the validation episode, fixed-state and G4 files byte for byte.

The [reproduction guide](../../python/README.md#four-method-comparison) covers training and replay. To check the archive using only Python's standard library, run these commands at the repository root.

```bash
python3 python/pursuit/compare_report.py --check
python3 python/pursuit/returns.py --check
```

**Next experiment.** Cross scalar and quantile targets with random and imitation initialization, including the missing imitation-initialized scalar DQN. Use ten seeds, a matched transition budget and a new set of untouched layouts. This would separate the contribution of pretraining from the contribution of distributional learning.
