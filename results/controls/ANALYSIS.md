# Does reinforcement learning beat the teacher it starts from?

**Not reliably.** On 36 new maps the frozen imitation teachers captured P5 in **58.2%** of episodes. None of 14 fine-tuned configurations was reliably better, at the training budget of the first version (122,880 moves per run) or at four times that budget. The highest average was 61.2%, a gain of 3.0 points with a 95% interval of −1.8 to 7.8.

[Paper](../../docs/paper.pdf) · [Protocol](PROTOCOL.md) · [Deviations](DEVIATIONS.md) · [Reproduce](../../docs/CONTROLS.md) · [Definitions of P5, the oracle and the controllers](../../docs/DEFINITIONS.md)

![Capture for three critics with neither change, five-step targets, the teacher penalty or both, at two training budgets](../../paper/figures/controls_factorial.png)

This study answers objections to the [finite-horizon benchmark](../horizon/ANALYSIS.md). It trains 140 new models (14 configurations, ten seeds) and replays the 120 archived ones. Intervals resample training seeds **and** maps. They are not adjusted for multiple comparisons. *Resolved* means that the interval excludes zero.

## 1. The benchmark had left out its strongest baseline

On the benchmark's own twelve maps, the frozen teachers capture in **67.1%** of episodes. Every fine-tuned policy averages less.

| Archived policy − frozen teacher | Gap (pp) | 95% interval |
|---|---:|---:|
| Five-step targets | −3.5 | −10.8 to 3.3 |
| Teacher penalty | −4.1 | −8.5 to −0.1 |
| Time + penalty + mask (primary) | −4.2 | −8.4 to −0.5 |
| QR-DQN | −10.3 | −19.7 to −1.4 |
| Flow matching | −13.2 | −23.0 to −4.6 |
| Original hybrid | −28.9 | −40.2 to −18.8 |

The advertised rise from 38% to 63% is therefore mostly damage that the teacher penalty prevented. [All contrasts](contrasts.csv)

## 2. Equal treatment removes the hybrid's lead

| 36 new maps, P5 | Published budget | Four times the budget |
|---|---:|---:|
| Frozen teacher, no learning | 58.2% | 58.2% |
| Frozen teacher + repeat penalty, no learning | 60.6% | 60.6% |
| Hybrid | 33.8% | 47.6% |
| Hybrid + five-step targets | 50.0% | **61.2%** |
| Hybrid + teacher penalty | 54.7% | 58.7% |
| Hybrid + both | 56.0% | 59.7% |
| QR-DQN | 54.3% | 54.1% |
| QR-DQN + five-step targets | 53.6% | 59.9% |
| QR-DQN + teacher penalty | 57.7% | 57.8% |
| QR-DQN + both | 58.2% | 58.1% |
| Flow matching | 50.5% | 51.0% |
| Flow matching + five-step targets | 48.8% | 58.6% |
| Flow matching + teacher penalty | 57.8% | 57.6% |
| Flow matching + both | 57.8% | 58.6% |
| Scripted G4 | 17.4% | 17.4% |

With the penalty on every critic, the hybrid trails QR-DQN by 3.0 points (1.3 to 4.9) and flow matching by 3.2 (1.5 to 5.1) at the published budget. At the long budget the critics cannot be told apart. [Capture rates](capture.csv)

The repeat penalty lowers the score of moves to positions already visited in the episode. It needs no training and adds 2.4 points (1.4 to 3.5) to the teacher. It was not tried on the fine-tuned policies.

## 3. Five-step targets help, and target refresh is not the reason

At the long budget, five-step targets add 13.6 points to the hybrid, 5.9 to QR-DQN and 7.6 to flow matching. All three are resolved. At the published budget they help only the hybrid (16.2). Once the penalty is active they add at most 1.3.

Slow reward propagation through a rarely refreshed target network was a plausible explanation. Refreshing ten times as often changed the one-step hybrid by −0.2 points (−4.5 to 3.7) and by 0.2 at the long budget (−2.5 to 3.7). The five-step gain stayed at 18.2 and 11.9 points under fast refresh.

## 4. Training had stopped too early

![Validation capture during training for each critic](../../paper/figures/controls_curves.png)

Without the penalty, every critic loses skill at first. The one-step hybrid drops from 43% to 10% on the validation maps and is still below its starting point after 491,520 transitions. Three hybrids were still gaining 9 to 11 points over the last quarter of the published budget. On the test maps, four times more training raised 8 of 14 configurations by 3.7 to 14.2 points. In the last quarter of the long budget no change is resolved, but six maps give little precision. [Curves](validation_curves.csv) · [Convergence test](convergence.csv)

## 5. The ranking depends on the evader

| 36 new maps, long budget | P5 | P5, 10% random moves | Path-distance evader |
|---|---:|---:|---:|
| Six main configurations without the penalty | 47.6–61.2% | 75.3–83.4% | 81.0–93.9% |
| Six configurations with the penalty | 57.6–59.7% | 99.0–99.2% | 99.3–99.6% |
| Frozen teacher | 58.2% | 99.1% | 99.2% |
| Scripted G4 | 17.4% | 99.3% | 91.1% |

On the published maps, 10% noise lifts G4 from 18.7% to 99.4% and QR-DQN from 56.8% to 79.5%. Fine-tuning without the penalty makes controllers worse at an easier game. Evaluating only against the training evader hides this. [All evaders](evaders.csv)

![Capture on the published maps as P5 errs more often](../../paper/figures/controls_evaders.png)

## 6. Forecasts

The primary benchmark policy predicts 91.5% and achieves 62.9%. Its Brier score (0.314) is worse than a constant forecast (0.286). A logistic recalibration fitted on the six validation maps swings to underconfidence (41.5%), since those maps are harder, and only matches the constant. The hybrid with both changes at the long budget predicts 60.9% and achieves 59.7%, with a calibration error of 0.042 and a Brier score of 0.233 (constant 0.263). [Scores](calibration.csv) · [Reliability data](reliability.csv)

## 7. Uncertainty of the published claims

| Benchmark contrast | Gap (pp) | Seeds only | Seeds and maps |
|---|---:|---:|---:|
| Primary − original hybrid | +24.7 | 17.3 to 32.1 | 15.0 to 35.8 |
| Primary − QR-DQN | +6.2 | −0.8 to 13.2 | −2.9 to 15.8 |
| Primary − flow matching | +9.1 | 0.6 to 17.5 | **−0.3 to 19.1** |
| Primary − teacher penalty alone | −0.1 | −1.6 to 1.4 | −1.9 to 1.4 |
| Time input − original hybrid | +0.1 | −4.4 to 4.6 | −4.3 to 4.7 |

The lead over flow matching is no longer resolved. Time awareness shows no benefit. [Table](published_intervals.csv)

## 8. An unplanned observation

In the 12 new mazes, five-step targets without the penalty beat the teacher by 11 to 14 points for all three critics at the long budget, with intervals above zero. In rooms and open arenas the same models average 2 to 7 points below it. This was noticed after seeing the data and needs a fresh test. [By family](by_family.csv) · [Contrasts](family_contrasts.csv)

## Checks and limits

- Replaying the archived models on another processor reproduces each published average within 0.1 points. Retraining five of them gives averages within 2.6 points, and every interval includes zero. [Parity](parity.csv)
- Training ran on one Colab T4 GPU. 55 matching CPU runs had finished before the [move to the GPU](DEVIATIONS.md). After 192 batches their validation capture differs by 0.35 points on average (standard error 0.55).
- All models trained against P5. Nothing here tests a stronger or adaptive evader.
- Maps come from the generators used in training. No setting was tuned, so another learning rate or penalty schedule might beat the teacher.
- A true gain of about 3 points over the teacher remains plausible for the best configurations.
