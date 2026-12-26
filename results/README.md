# Experiment results

[Overview](../README.md) · [Reproduce the main numbers](../docs/GETTING_STARTED.md) · [Implementation guide](../docs/README.md)

The studies ask different questions. A new starting position on a familiar layout tests a different skill from playing on an unfamiliar layout. Capture means reaching Pac-Man or swapping cells with it within 100 simultaneous moves.

## Choosing the right comparison

| Study | Where the ghosts were evaluated | Main observation against the scripted evader [P5](../docs/DEFINITIONS.md) |
| --- | --- | --- |
| [Matched controls](controls/ANALYSIS.md) | 36 new layouts from the same generators, 10 seeds for each of 14 configurations | The frozen imitation teacher captured 58.20%. The best fine-tuned average was 61.19%, an unresolved gain of 3.0 points (−1.8 to 7.8). |
| [Finite-horizon GNN ablations](horizon/ANALYSIS.md) | 12 further layouts, 10 seeds for each of 12 policies | The horizon-aware hybrid reached 62.92%. Five-step targets alone reached 63.60% and teacher regularization alone reached 63.00%. The frozen teacher, played later on the same cases, reached 67.11%. |
| [Hybrid GPU comparison](hybrid/ANALYSIS.md) | 12 fresh layouts, 10 seeds per method | QR-DQN captured 53.57%, flow 51.47% and the hybrid 20.32%. Every method started from imitation. |
| [Conditional flow matching](flow/ANALYSIS.md) | Same 12 Phase 2 maps, 10 seeds per variant | GNN flow averaged 59.71% after imitation initialization and 40.99% from scratch. Warm QR-DQN reached 62.24%. |
| [Joint-action GNN study](phase2/ANALYSIS.md) | 12 new maps, 10 seeds per configuration | GNN imitation led at 66.29%. Imitation-initialized GNN QR-DQN averaged 62.24% and the matched scalar method averaged 60.24%. |
| [Four Python methods](four_way/REPORT.md) | 6 validation and 15 benchmark layouts, 5 seeds per method | Imitation-initialized QR-DQN captured P5 in 46.09% of benchmark episodes. Scalar DQN averaged 37.86%, graph imitation 34.60% and scratch QR-DQN 34.07%. |
| [Graph imitation](graph_policy/REPORT.md) | 15 qualifying benchmark layouts, 5 seeds | Graph features and a repeat penalty yielded 34.60% capture, compared with scripted G4 at 17.57%. |
| [E1 · Single layout](e1/REPORT.md) | New starts on `loops_a`, 10 seeds per method | VDN averaged 64.9% capture, shared DQN 54.5% and independent DQN 53.6%. VDN ranged from 0.8% to 96.8% across seeds. |
| [E3 · Multiple layouts](e3/REPORT_STATS.md) | 17 held-out layouts, 2 seeds per method | Mean capture was 0.3% for VDN, 0.1% for shared DQN and 0.2% for independent DQN. The [stopping decision](e3/DEVIATIONS.md) explains why only two of four planned seeds ran. |
| [Behaviour cloning](imit/REPORT.md) | 15 qualifying test layouts, 2 seeds per configuration | The validation-selected shared model chose an optimal joint action in 66.2% of fixed state evaluations and captured P5 in 7.6% of episodes. |
| [Imitation diagnostics](imitdiag/REPORT.md) | Primarily 4 training layouts, 1 seed | A network that fitted the training labels perfectly still missed captures when it chose its own moves. |
| [M1 · Dataset Aggregation (DAgger)](imitm1/REPORT.md) | 24 training layouts and 6 validation layouts, 1 seed | The wider network reached 92.1% capture on training layouts after six rounds, versus 64.5% for a control with the same number of updates. It captured P5 in 75 of 1,200 validation episodes. |
| [RL fine-tuning](rlinit/REPORT.md) | 24 training layouts, 2 seeds for the three-step TD condition | Starting at 92.1%, the two runs fell to 17.1% and 12.1% capture, averaging the last two evaluations of each run. |

E1's estimated VDN advantage over the scripted G3 baseline was 25.1 percentage points. The 95% bootstrap interval ranged from −2.3 to +49.3 points, so the planned comparison was inconclusive. The smaller seed counts in later studies limit conclusions about training variability.

## How to read the imitation scores

The [map collection](../maps/e3/README.md) has 24 training, 6 validation and 18 test layouts. E3 reported `vendored_wrap` separately. The imitation study applied a stricter, [prespecified rule](imit/PROTOCOL.md). The oracle had to guarantee capture against P5 within 90 moves from at least 99% of eligible starting positions. Fifteen test layouts qualified. The report lists `arena_pillars`, `arena_pillars_wrap` and `vendored_wrap` separately.

The [oracle](imit/ORACLE.md) evaluates each possible pair of ghost moves against every move that P5 might play at that state. It accepts all joint actions that minimise the worst-case remaining capture time. The guarantee depends on the opponent's policy.

| Policy and observation | Optimal joint actions | Capture vs random | Capture vs distance-based | Capture vs minimax |
| --- | ---: | ---: | ---: | ---: |
| Shared, original board | 47.8% | 37.8% | 1.1% | 1.0% |
| Shared, ghost-centred | 59.8% | 64.4% | 9.5% | 6.0% |
| Shared, ghost-centred with distance | **66.2%** | **75.5%** | **21.1%** | **7.6%** |
| Joint, ghost-centred with distance | 65.5% | 73.9% | 20.2% | 11.8% |

The shared policy lets each ghost choose a move independently using the same network. The joint policy chooses the pair together. The shared configuration in bold had the highest validation score for optimal actions. On the test layouts, the joint model captured P5 more often. For context, the [scripted G4 team](imit/episodes/refs.test.csv) captured P5 in 17.6% of episodes and the [oracle](imit/REPORT.md) in 100%.

### Where the denominators come from

- **Fixed states.** Each layout contributes 2,000 states from oracle trajectories and 2,000 states sampled uniformly from non-terminal states with finite capture time. Across 15 layouts and two training seeds, that gives 120,000 evaluations. The same test states are reused across seeds.
- **Full episodes.** Each opponent has 500 starts per layout and seed, giving 15,000 episodes. One missed move can change the next state and the rest of the pursuit.
- **Checkpoint selection.** The [validation results](imit/summary.csv) determine the model and epoch. The episode files also contain final-epoch rows marked `@last`. Mixing these with the selected checkpoints doubles the episode count.

Run `python3 scripts/check_imitation.py` from the repository root to recompute the table. The [state files](imit/states/) and [episode files](imit/episodes/) contain the per-layout counts. The [original analysis](../scripts/imit_report.py) covers all six configurations.

## Protocols, analyses and saved models

| Study | Design | Evidence and analysis |
| --- | --- | --- |
| E1 | [Experiment plan](../docs/EXPERIMENT_PLAN.md) | [Evaluation data](e1/eval_summary.csv) · [Analysis](../scripts/analyze_e1.py) |
| E3 | [Protocol](e3/PROTOCOL.md) · [Deviations](e3/DEVIATIONS.md) | [Evaluation data](e3/eval_summary.csv) · [Analysis](../scripts/analyze_e3.py) |
| Imitation | [Protocol](imit/PROTOCOL.md) · [Oracle counts](imit/oracle_stats.csv) | [Summary](imit/summary.csv) · [Runner](../scripts/run_imit.sh) |
| Diagnostics | [Protocol](imitdiag/PROTOCOL.md) | [Tables](imitdiag/TABLES.md) · [Analysis](../scripts/imitdiag_report.py) |
| DAgger | [Protocol](imitm1/PROTOCOL.md) | [Tables](imitm1/TABLES.md) · [Final models and checksums](imitm1/models/) |
| Fine-tuning | [Protocol](rlinit/PROTOCOL.md) | [Tables](rlinit/TABLES.md) · [Analysis](../scripts/rlinit_report.py) |

The two archived M1 checkpoints are DAgger models. The behaviour cloning results above come from a separate experiment whose selected checkpoints are not included. The committed evaluation tables allow readers to check those numbers without retraining.
