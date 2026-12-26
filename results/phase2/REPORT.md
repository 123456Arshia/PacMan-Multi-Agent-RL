# Two-agent pursuit against P5 on new maps

The highest mean capture rate was **66.29%** (15,910 / 24,000 with `gnn_il`). Scripted G4 achieved 20.50%.

Every training seed faced the same 200 starts on each of 12 layouts with a 100-step limit. Sample SD measures variation across ten training seeds on this fixed set of 2,400 starts.

| Policy | Capture | Seed SD (pp) | vs G4 (pp) | Optimal in play | Wins after deviation |
|---|---:|---:|---:|---:|---:|
| `il` | 31.42% | 2.22 | +10.92 | 73.30% | 5,595 |
| `dqn` | 45.35% | 2.90 | +24.85 | 63.96% | 10,202 |
| `warm_dqn` | 50.42% | 3.60 | +29.92 | 65.69% | 11,245 |
| `qr` | 45.39% | 5.55 | +24.89 | 64.54% | 10,088 |
| `warm_qr` | 51.44% | 4.92 | +30.94 | 66.39% | 11,190 |
| `gnn_il` | 66.29% | 1.74 | +45.79 | 80.83% | 12,908 |
| `gnn_dqn` | 49.55% | 4.45 | +29.05 | 65.55% | 11,099 |
| `gnn_warm_dqn` | 60.24% | 3.33 | +39.74 | 70.05% | 13,064 |
| `gnn_qr` | 49.03% | 3.65 | +28.53 | 66.02% | 10,855 |
| `gnn_warm_qr` | 62.24% | 5.24 | +41.74 | 69.90% | 13,632 |

The `gnn_` prefix denotes message passing over joint actions. IL uses imitation with a repeat penalty. DQN uses scalar Double DQN and QR estimates return quantiles. The `warm_` variants start from imitation weights. In-play optimality pools all decisions against the P5 oracle. A deviation is any move outside its optimal set. Counts of wins with a deviation are descriptive because different policies visit different states.

## Main comparisons for imitation-initialized GNN QR-DQN

Relative to **GNN scalar Double DQN** with imitation initialization, the mean change was **+2.00 points** with a higher rate in 8 of ten seeds.

Relative to **MLP QR-DQN** with imitation initialization, the mean change was **+10.80 points** with a higher rate in 9 of ten seeds.

These comparisons describe training variation on new maps from the same generator families. The earlier study used a different set of maps.

## Paired changes in capture rate

Each difference subtracts the reference rate within the same seed, layout and start. SD uses the ten seed-level differences. Gains and losses count episodes with opposite outcomes.

| Policy | Reference | Mean (pp) | SD (pp) | Seeds ahead | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|
| `gnn_il` | `il` | +34.87 | 3.24 | 10/10 | 8,928 | 559 |
| `gnn_dqn` | `dqn` | +4.20 | 6.00 | 7/10 | 3,425 | 2,416 |
| `gnn_warm_dqn` | `warm_dqn` | +9.82 | 5.23 | 9/10 | 4,606 | 2,248 |
| `gnn_qr` | `qr` | +3.65 | 5.40 | 8/10 | 3,230 | 2,355 |
| `gnn_warm_qr` | `warm_qr` | +10.80 | 6.75 | 9/10 | 4,636 | 2,045 |
| `qr` | `dqn` | +0.04 | 6.00 | 5/10 | 2,752 | 2,743 |
| `warm_qr` | `warm_dqn` | +1.02 | 2.90 | 6/10 | 2,358 | 2,112 |
| `warm_dqn` | `dqn` | +5.07 | 4.97 | 9/10 | 3,551 | 2,335 |
| `warm_dqn` | `il` | +19.00 | 4.57 | 10/10 | 6,267 | 1,708 |
| `warm_qr` | `qr` | +6.05 | 8.73 | 7/10 | 3,699 | 2,246 |
| `warm_qr` | `il` | +20.02 | 5.71 | 10/10 | 6,454 | 1,649 |
| `gnn_qr` | `gnn_dqn` | -0.52 | 5.25 | 4/10 | 2,660 | 2,785 |
| `gnn_warm_qr` | `gnn_warm_dqn` | +2.00 | 5.04 | 8/10 | 2,617 | 2,138 |
| `gnn_warm_dqn` | `gnn_dqn` | +10.69 | 3.94 | 10/10 | 4,542 | 1,977 |
| `gnn_warm_dqn` | `gnn_il` | -6.05 | 3.79 | 0/10 | 3,099 | 4,551 |
| `gnn_warm_qr` | `gnn_qr` | +13.20 | 7.22 | 9/10 | 4,960 | 1,791 |
| `gnn_warm_qr` | `gnn_il` | -4.05 | 5.98 | 4/10 | 3,424 | 4,397 |

Warm starts have additional supervised training. Fine-tuning comparisons against IL also change the repeat penalty. Compare QR against DQN at the same initialization and architecture to assess distributional learning.

[Summary](summary.csv) · [Seeds](by_seed.csv) · [Maps](by_map.csv) · [Maps and seeds](by_map_seed.csv) · [Pairs](paired.csv) · [Paired seeds](paired_by_seed.csv)
