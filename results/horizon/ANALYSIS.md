# What improved capture on the 12 new maps?

The horizon-aware hybrid GNN caught P5 in **15,101 of 24,000 episodes (62.92%)**. The original hybrid caught it in 38.23%. The new policy finished ahead in all ten paired training seeds and on all twelve maps when averaged over seeds.

**Continuing imitation during RL accounts for most of the gain in the primary combination.** Adding only the frozen teacher penalty reached 63.00%. Adding only five-step targets produced the highest mean, 63.60%, with more variation between runs. The time input and mask showed no clear additional benefit once the teacher penalty was in place.

> **Later findings change the reading of this page.** The numbers below are unchanged. The [matched-control study](../controls/ANALYSIS.md) added what this benchmark lacked.
> - The **frozen teacher**, without any reinforcement learning, captures in **67.1%** of the same episodes. All twelve policies average less. The gains below are mostly damage avoided.
> - QR-DQN and flow matching had received neither the teacher penalty nor five-step targets. With equal treatment the hybrid has no advantage.
> - The intervals below hold the twelve maps fixed. With maps resampled, the lead over flow matching is **−0.3 to 19.1** points and the lead over QR-DQN −2.9 to 15.8.
> - Several policies were still improving when training stopped.
> - Every result here is against one evader. With 10% random moves by P5, scripted G4 reaches 99.4% and QR-DQN 79.6%.
> - *Oracle* means the best response to P5, as [defined here](../../docs/DEFINITIONS.md).

[Protocol](PROTOCOL.md) · [Numerical report](REPORT.md) · [Reproduction guide](../../docs/HORIZON.md) · [Model](../../python/horizon_study/model.py) · [Data checks](../../scripts/horizon_check.py)

![Ten seed capture rates and paired 95% intervals for all twelve methods. The teacher penalty and five-step targets make the largest individual gains.](comparison.png)

## How the primary method compared

Both ghosts choose a pair of moves through one centralized graph neural network. Its nodes are alternative joint actions. Each hybrid estimates the probability of capture and the time to capture conditional on success. The primary method receives the remaining time, rules out captures after the deadline and penalizes deviations from a frozen imitation teacher during training. At test time the GNN acts on its own.

| Comparator | Capture | Primary minus comparator | Paired 95% interval | Seeds ahead | Maps ahead |
|---|---:|---:|---:|---:|---:|
| Original hybrid | 38.23% | +24.69 pp | +17.32 to +32.06 | 10/10 | 12/12 |
| QR-DQN | 56.74% | +6.18 pp | −0.79 to +13.15 | 7/10 | 8/12 |
| Flow matching | 53.87% | +9.05 pp | +0.55 to +17.55 | 7/10 | 9/12 |

The QR-DQN interval includes zero. A [post hoc check](paper_stats.csv) adjusted the three primary paired tests using Holm’s procedure. The adjusted P values were 0.00010 for the original hybrid and 0.079 for both QR-DQN and flow matching. This check was added after the original protocol and leaves the unadjusted intervals unchanged. The advantage over flow matching was positive in the unadjusted interval, with a lower limit close to zero. Across seeds the primary model ranged from 60.04% to 65.75%, with a sample SD of 1.72 percentage points. The SD was 10.61 points for the original hybrid, 8.64 for QR-DQN and 11.16 for flow matching. Scripted G4 captured 448 of 2,400 starts (18.67%). The oracle captured on all 2,400 starts.

[Individual seeds](by_seed.csv) · [Matched outcomes](paired.csv) · [Paired seed differences](paired_by_seed.csv) · [Maps](by_map.csv) · [Map by seed](by_map_seed.csv)

## Six changes tested separately

Each row below adds just one change to the original hybrid. All policies, including the two control methods, share the same imitation initialization within each seed. Only the variants with a teacher penalty keep using that teacher during RL.

| Individual change | Capture | Seed SD | Change from original | Interpretation |
|---|---:|---:|---:|---|
| Five-step targets | 63.60% | 5.41 pp | +25.37 pp | Highest mean. Each update can use up to five observed moves. |
| Teacher KL penalty | 63.00% | 1.54 pp | +24.76 pp | Large improvement with consistent results across seeds. |
| Prioritized replay | 42.15% | 9.17 pp | +3.92 pp | The paired interval spans losses and gains. |
| Remaining-time input | 38.36% | 12.90 pp | +0.12 pp | Little change in the mean. |
| Feasible-time mask | 24.40% | 14.15 pp | −13.83 pp | Restricting times alone reduced capture. |
| Auxiliary Brier loss | 20.68% | 12.63 pp | −17.55 pp | Training on realized exploratory outcomes hurt greedy evaluation. |

The teacher penalty plus remaining time achieved 62.50%. Adding the feasible-time mask brought it to 62.92%, a 0.42-point change with a paired interval of −0.83 to +1.67. Adding five-step targets, prioritized replay and the auxiliary loss together brought it to 62.29%. The data do not identify each interaction within that final group.

A [post-hoc paired comparison](posthoc.csv) puts the primary method 0.075 points below the teacher penalty alone (95% interval −1.55 to +1.40). The 0.60-point lead of five-step targets over the teacher penalty has an interval of −3.33 to +4.53. The top means are too close to establish a winner. For a simple, stable baseline, use the hybrid with just the teacher penalty. The [matched controls](../controls/ANALYSIS.md) later tested the frozen teacher, both interventions and their combination on a fresh split.

## Map dependence

| Family | Original hybrid | Five-step targets | Teacher KL | Primary method | QR-DQN | Flow matching |
|---|---:|---:|---:|---:|---:|---:|
| Maze | 28.41% | 62.68% | 62.66% | 61.54% | 62.41% | 56.38% |
| Rooms | 33.26% | 57.10% | 57.95% | 58.64% | 54.18% | 52.75% |
| Open arena | 53.03% | 71.03% | 68.38% | 68.59% | 53.64% | 52.49% |

[Individual map differences](../../paper/figures/map_effects.pdf) show that open arenas account for most of the mean advantage over QR-DQN. QR-DQN led by 0.88 points in mazes. Each [family](by_family.csv) has only four layouts. Compare methods within this study. The earlier hybrid, flow and Phase 2 reports used different test layouts.

## Why good actions can still lead to losses

The primary model chose an oracle-optimal opening move on 94.21% of starts, versus 84.49% for the original hybrid, 93.69% for QR-DQN and 93.48% for flow matching. By move ten, 60.73% of its episodes had stayed optimal through that point or an earlier capture. Only 34.11% met that criterion by move twenty. Over the whole pursuit, it made an oracle-optimal choice on 78.75% of moves.

The ability to recover matters. Of 15,101 wins by the primary model, **12,468 included at least one move outside the oracle's optimal set**. A deviation can delay capture while leaving enough time to win. The primary policy revisited a state in 25.65% of episodes, compared with 59.93% for the original hybrid and 52.99% for QR-DQN. Revisiting a position is associated with the trajectory and its length. These counts cannot establish a cause of failure.

[Opening decisions, recovery and training captures](diagnostics.csv) · [Diagnostics by seed](diagnostics_by_seed.csv)

### Follow-up analysis of matched openings

We grouped 24,000 paired trials by whether the first decision belonged to the optimal set for each policy. This exploratory check was added after the first version of the paper. Each row compares the horizon-aware hybrid to the original hybrid on identical layouts, starting positions and training seeds.

| Who chose an optimal opening? | Matched pairs | Both captured | Only horizon-aware captured | Only original captured | Both timed out | Net captures |
|---|---:|---:|---:|---:|---:|---:|
| Both | 19,896 | 7,727 | 5,250 | 836 | 6,083 | +4,414 |
| Horizon-aware only | 2,714 | 342 | 1,274 | 69 | 1,029 | +1,205 |
| Original only | 382 | 29 | 113 | 18 | 222 | +95 |
| Neither | 1,008 | 99 | 267 | 56 | 586 | +211 |
| **Total** | **24,000** | **8,197** | **6,904** | **979** | **7,920** | **+5,925** |

Even when both policies opened optimally, the horizon-aware policy captured in 12,977 of 19,896 trials (65.22%) and the original captured in 8,563 (43.04%). This group accounted for **4,414 of 5,925 net additional captures**. Each controller could choose a different optimal move at a tie. The data distinguish the quality of the opening from the final outcome, but they cannot isolate the effect of later decisions or show that the two trajectories began with identical actions.

[Counts for all three references](opening_outcomes.csv) · [Definitions and denominators](../../docs/DATA.md#matched-outcomes-by-opening-decision) · [Reproduction script](../../scripts/opening_outcomes.py)

## Capture and forecast quality give different rankings

The primary policy predicted a mean first-action capture probability of **91.46%**, even though it achieved 62.92%. The five-step method underestimated success at 33.56% predicted versus 63.60% achieved. A policy can rank actions well while misjudging its own chances.

The combination of all six changes had the lowest first-action return CRPS (0.1713) and the lowest capture Brier score among hybrids (0.2362). It predicted 71.96% capture and achieved 62.29%. Its predicted mean discounted return was 0.3864, close to the realized 0.3866. Agreement in the aggregate can conceal errors on individual cases. Each policy generates its own outcomes, so the difficulty of prediction also differs. The first-action forecasts cannot measure calibration late in the episode.

[Forecast summary](forecasts_summary.csv) · [Forecasts by seed](forecasts_by_seed.csv)

## Execution and uncertainty

We ran the [fixed design](PROTOCOL.md) on Colab Pro using one NVIDIA L4, five workers, PyTorch 2.14.1+cu130 and CUDA 13.0. The neural networks used CUDA. CPU code ran the simulator and constructed features. The 120 fitted models received 14,745,600 transitions and 230,400 optimizer steps in total. All checkpoints were frozen before the new test episodes. All ten seeds were retained. The 2,400 validation smoke episodes were excluded.

The 288,000 learned episodes reuse 200 common starts on each of [12 new maps](../../maps/horizon/README.md). One layout received a second deterministic start draw to remove duplicate positions before testing. The 95% intervals use ten paired training-seed differences with nine degrees of freedom. They describe variation on these fixed maps and starts, with no adjustment for multiple comparisons. They exclude uncertainty from resampling maps. QR-DQN and flow matching also differ from the hybrids in reward shaping, size and initialization scale.

The raw export matched SHA-256 `6e50ad22bffee2e7c9faf4043cb1f57e4c1e5282c056ed13ada45f0c8a899b56`. All 120 checkpoints loaded with finite values. We verified CUDA storage metadata, training budgets, teacher hashes, start streams and 24 reconstructed map file digests. An independent calculation reproduced the 34 planned contrasts and the aggregate forecast scores from the raw records.

[Runtime](runtime.txt) · [Training metadata](run.json) · [Freeze record](frozen.json) · [Checksums](SHA256SUMS) · [Weights](models/) · [Episode log](test_episodes.csv)
