# Hybrid GNN on twelve fresh pursuit maps

**QR-DQN achieved the highest mean capture rate at 53.57%. Flow matching reached 51.47% and the hybrid reached 20.32%.** Both controls outperformed the hybrid in every training seed and on every map when averaged across seeds. The QR-DQN versus flow difference remains uncertain.

[Paired results](REPORT.md) · [Protocol](PROTOCOL.md) · [Reproduction guide](../../docs/HYBRID.md) · [Critic](../../python/hybrid_study/model.py) · [Weights](models/)

![Ten seed rates, first-action return scores and differences by layout. Both comparison methods led the hybrid on all twelve layouts.](comparison.png)

## Which controller caught the evader?

| Method | Captures | Capture rate | Seed SD | Oracle-optimal opening | Oracle-optimal decisions in play |
|---|---:|---:|---:|---:|---:|
| GNN QR-DQN | 12,857 / 24,000 | 53.57% | 3.15 pp | 92.80% | 68.19% |
| GNN flow matching | 12,353 / 24,000 | 51.47% | 6.26 pp | 92.78% | 67.44% |
| GNN hybrid | 4,878 / 24,000 | 20.32% | 8.24 pp | 80.44% | 61.35% |
| Scripted G4 | 231 / 2,400 | 9.62% | — | — | — |

All three learned methods began with the same imitation teacher within a seed. Each faced the same 2,400 starts. Each capture rate pools ten training seeds, with sample SD in percentage points. The opponent was P5 and the limit was 100 simultaneous moves. The oracle succeeded on all 2,400 starts. The 72,000 learned episodes include repeats of the same starting cases across seeds and policies. These layouts differ from those used in the earlier flow comparison.

The hybrid trailed QR-DQN by **33.25 points** (paired 95% interval for hybrid minus QR-DQN, −39.46 to −27.04) and flow by **31.15 points** (−38.95 to −23.34). The largest gap was in mazes, where the hybrid captured 8.15%, QR-DQN 59.51% and flow 55.15%. Even the hybrid's best seed achieved only 33.71%. Its weakest seed captured 5.54%. All seeds were retained.

QR-DQN led flow by 2.10 points, with a paired interval from −2.42 to +6.62. It led in six seeds and on nine maps. Use QR-DQN as the working baseline for capture, given its mean and smaller seed variation. The intervals use ten paired seed differences on these fixed maps. They are exploratory and exclude uncertainty from drawing new maps.

[Seeds](by_seed.csv) · [Maps](by_map.csv) · [Seed by map](by_map_seed.csv) · [Paired starts](paired.csv) · [Comparisons by seed](paired_by_seed.csv)

## Why the hybrid result matters

The original flow study found that some predicted returns were impossible. The hybrid assigns probability only to timeout and capture at each of the 100 feasible times. It solved the support problem by construction. The new measurements show that choosing the right support still leaves substantial errors in the probabilities and in the resulting actions.

**Overconfidence.** Across its 24,000 first actions, the hybrid predicted a mean capture probability of 62.59%. Its actual capture rate was 20.325%, a gap of 42.27 percentage points. Every seed overpredicted capture. For the 17,576 forecasts between 60% and 70%, the average prediction was 64.43% and the realized frequency was 20.85%. On the 4,878 successful pursuits, the conditional mean timing prediction was 58.37 moves and the actual mean was 50.00. The mean absolute timing error was 21.07 moves. These are pooled diagnostics with a single realized outcome per model and start.

**Early decisions.** The first move gives a comparison on identical states. The hybrid selected an oracle-optimal joint move in 80.44% of starts, against roughly 92.8% for both controls. By ten moves, only 31.64% of hybrid episodes had avoided an oracle deviation through that point or earlier capture. The corresponding rates were 51.27% for QR-DQN and 51.70% for flow. Later decisions depend on the states each policy reaches. A deviation can still lead to a capture.

**Training evidence.** At equal interaction budgets, the hybrid recorded 2,369 captures during training, QR-DQN 5,970 and flow 6,076. These are counts under exploration. Each model experienced a different set of trajectories. By the final quarter of training, the hybrid had 844 captures against 2,123 and 2,054 respectively. The difference was visible before testing. These logs cannot separate the effects of the loss, initialization, reward representation and state visitation.

[Hybrid probability diagnostics](hybrid_calibration.csv) · [Opening moves and training captures](diagnostics.csv) · [Training logs](train/)

## Interpreting forecast scores

| Method | Predicted mean return | Realized mean return | CRPS | CRPS for always predicting timeout | Mass in the positive gap |
|---|---:|---:|---:|---:|---:|
| Hybrid | 0.3611 | 0.1274 | 0.1886 | 0.1274 | 0% |
| QR-DQN | 0.4663 | 0.3281 | 0.2997 | 0.3281 | 23.27% |
| Flow matching | 0.4694 | 0.3174 | 0.2462 | 0.3174 | 28.33% |

A timeout returns zero. A capture on move k returns 0.99 raised to k − 1. There are no positive returns below 0.99^99. We score each first-action distribution against its own policy's realized return using the continuous ranked probability score (CRPS), where lower is better.

The hybrid's smaller raw CRPS needs context. It timed out nearly four times in five. A forecast putting all mass on timeout would score 0.1274 on the same hybrid episodes, better than the hybrid's 0.1886. Both controls beat their respective timeout-only forecasts. The timeout check, opening analysis and reliability bins are exploratory diagnostics. The three policies generate different outcome distributions, so raw CRPS across policies cannot establish which would predict a common action sequence best.

[Forecast summaries](forecasts_summary.csv) · [Forecasts by seed](forecasts_by_seed.csv) · [Raw distributions, compressed CSV](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/hybrid-forecasts.csv.gz) · [Recorded episodes](test_episodes.csv)

To restore the distribution file locally, run `python3 scripts/fetch_forecasts.py --study hybrid` from the repository root.

## Design limits and follow-up experiment

The hybrid GNN has 16,426 trainable parameters. Each control has 10,816. The hybrid uses a capture logit with imitation scale 0.20 and uniform initial timing. QR-DQN and flow use scale 0.025 with potential-shaped targets. All use legal Double DQN selection, the same message-passing graph, the same optimizer and equal update and transition budgets. None receives elapsed time as a feature. The hybrid always predicts over a 100-step support and relies on terminal flags to learn timeouts. These differences prevent attribution to a single mechanism.

The [finite-horizon study](../horizon/ANALYSIS.md) subsequently tested the remaining-time input and the feasible-time mask separately and in combination with teacher regularization. It used a new test split and refitted the original hybrid alongside the new variants. Compare methods against that refitted baseline when estimating the effect of a change.

## Execution and verification

We generated 12 [new layouts](../../maps/hybrid/README.md) and checked them against all 180 prior layouts. One candidate failed the solver filter. A preliminary start stream repeated a position. Before any learned evaluation, all layout names received the same hybrid prefix for distinct deterministic start streams, preserving geometry and eligibility. The final split passed novelty, start uniqueness and oracle checks.

Colab Pro ran on a Tesla T4 with CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.13.18 and NumPy 2.4.6. Training took 21.5 minutes and evaluation took 8.1 minutes, excluding setup. Neural inference and the 57,600 gradient updates used CUDA. The CPU simulator and graph features supplied 3,686,400 training transitions. The 600 smoke episodes used a separate validation layout and are excluded.

The full source snapshot was fixed before GPU training. The 30 final checkpoints were frozen before test evaluation. The export checksum matched Colab's SHA-256 of `207063e4e3ba6e8a82132563ded6a5b4d442ae0feed6c7a94fb850e4aa9c5518`. The independent verifier checked all teacher hashes, CUDA storage tags, budgets and 24 reconstructed per-map episode and forecast hashes. All models loaded with finite tensors. Results use the original GPU runs.

[Run metadata](run.json) · [Freeze record](frozen.json) · [Runtime log](runtime.txt) · [Checksums](SHA256SUMS) · [Audit script](../../scripts/hybrid_check.py)
