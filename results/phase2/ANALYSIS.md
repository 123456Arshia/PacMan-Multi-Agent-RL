# How much did graph message passing help?

**Graph imitation achieved the highest capture rate, 66.29%.** For reinforcement learning, the strongest method was imitation-initialized graph QR-DQN at **62.24%**. It led the matched scalar Double DQN by 2.00 percentage points. Changing the network from an MLP to a GNN at the same warm QR-DQN objective made a larger difference of 10.80 points.

[Full paired report](REPORT.md) · [Training protocol](PROTOCOL.md) · [Reproduction](../../docs/PHASE2.md) · [Weights](models/) · [Data by map and seed](by_map_seed.csv)

![Mean P5 capture and ten seed-level results for the MLP and GNN under five learning conditions.](capture.png)

## Design and outcomes

A single controller chooses moves for both pursuers. Each legal move pair is a graph node. Pairs differing in one pursuer's action are neighbors. Two rounds of learned message passing allow the network to combine information about moves for either pursuer. The underlying maze enters the 43 node features. The GNN has 4,897 parameters for imitation, slightly fewer than the MLP's 4,929.

The study used **100 trained models**, ten runs for each combination of architecture and learning condition. Training used the 24 original training layouts. Each model faced 200 identical starts per map on [twelve fresh layouts](../../maps/phase2/README.md). Each rate pools 24,000 episodes. The sample SD in percentage points summarizes ten seeds, each facing the same 2,400 starts. Scripted G4 captured 492 of those 2,400 starts (20.50%). The [oracle](../../maps/phase2/oracle/) succeeded on all of them.

| Method | MLP capture | Seed SD | GNN capture | Seed SD | GNN gain |
|---|---:|---:|---:|---:|---:|
| Imitation | 31.42% | 2.22 | **66.29%** | 1.74 | +34.87 pp |
| Scalar Double DQN | 45.35% | 2.90 | 49.55% | 4.45 | +4.20 pp |
| Imitation → scalar Double DQN | 50.42% | 3.60 | 60.24% | 3.33 | +9.82 pp |
| QR-DQN | 45.39% | 5.55 | 49.03% | 3.65 | +3.65 pp |
| Imitation → QR-DQN | 51.44% | 4.92 | **62.24%** | 5.24 | +10.80 pp |

Each RL checkpoint received 122,880 transitions and 1,920 optimizer updates. Imitation initialization also uses a supervised eight-epoch teacher trained on 85,997 examples. Success is a capture within 100 simultaneous moves. All gaps use unrounded counts.

### What the matched comparisons tell us

- **Message passing.** The GNN improved mean capture in each training condition. For imitation it beat the MLP on every test map and all ten seeds, with 8,928 paired gains and 559 losses. For imitation-initialized QR-DQN it won on 11 of 12 maps and nine of ten seeds. Its paired seed SD was 6.75 points.
- **Return distribution.** With the GNN and imitation initialization held fixed, QR-DQN gained 2,617 captures and lost 2,138 against scalar Double DQN. It won in eight of ten seeds. The paired difference ranged from −6.79 to +10.88 points, with SD 5.04 points. With random initialization, GNN QR-DQN trailed GNN scalar DQN by 0.52 points. Quantile learning shows a small and variable advantage in the warm condition.
- **Initialization.** The GNN warm start improved scalar DQN by 10.69 points and QR-DQN by 13.20 points. Pure GNN imitation still beat the warm QR variant by 973 captures overall. Both imitation controllers have an episode-specific repeat penalty. RL controllers act greedily. This comparison cannot isolate how much comes from training versus memory.

[Seed differences](paired_by_seed.csv) · [All comparisons](paired.csv) · [Individual episodes](test_episodes.csv)

## The winner depended on the map family

| Test family | Scripted G4 | GNN imitation | GNN warm Double DQN | GNN warm QR-DQN |
|---|---:|---:|---:|---:|
| Maze | 4.63% | 50.30% | 65.74% | **70.18%** |
| Rooms | 17.63% | **76.36%** | 62.44% | 63.14% |
| Open | 39.25% | **72.21%** | 52.55% | 53.40% |

Each family contains four maps. The learned rates use 8,000 episodes per family, with 800 starts shared across seeds. These are exploratory totals from [the per-map counts](by_map.csv). The warm GNN QR policy won three of four mazes against GNN imitation and trailed it on all eight rooms and open layouts. This pattern suggests studying why RL helps long maze pursuits while reducing performance in the other families.

The action-level question also remains relevant. The warm GNN QR policy chose an oracle-optimal move on 69.90% of in-play decisions versus 80.83% for GNN imitation. Even so, it captured on 13,632 episodes containing a deviation, versus 12,908 for GNN imitation. The policies visit different states, and the oracle minimizes worst-case capture time. A stronger recovery experiment would restart each policy from the same perturbed states with the same repeat rule.

## Execution and replication

The Colab Pro high-RAM CPU run used eight workers, Python 3.13.18, PyTorch 2.14.1+cpu and NumPy 2.4.6. The training cell took 22.2 minutes and evaluation took 4.8 minutes. The original [source manifest and runtime](run.json), [frozen training hashes](frozen.json), [export hashes](SHA256SUMS) and [log](runtime.txt) accompany the results. The downloaded ZIP matched the SHA-256 printed by Colab. The local verifier recomputed every summary from all 240,000 recorded episodes and checked the training budgets. All 100 checkpoints loaded with finite tensors.

**Cross-platform replay caveat.** We ran seed 0 on the first test map, `maze_b_s4001`, twice on Apple Silicon with Python 3.11.5, PyTorch 2.11.0 and NumPy 1.26.4. Both local runs agreed exactly. All 1,000 MLP rows matched Colab. Among 1,000 GNN rows, 28 records differed in at least one field and two changed capture outcomes. GNN DQN gained start 56 and GNN QR-DQN gained start 148. The other eight methods had identical capture outcomes. The exact source of the differences remains unresolved. All reported rates retain the original Colab results. [Replay counts](mac_replay.csv) · [Replay script](../../scripts/phase2_replay.py)

The new maps come from the same generator families as training. The 15-map historical benchmark has a different composition. Cross-study changes in raw scores would mix method and layout effects. These paired results describe generalization on this fixed split. Future development should use training and validation data and reserve another new split for confirmation.
