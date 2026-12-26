# Graph-Based Multi-Agent Distributional Reinforcement Learning

## Generalization to new pursuit layouts

Freeze the design before evaluating any learned policy on the new test set. All networks control both pursuers centrally against the original simultaneous P5 evader. The 100-step horizon, tie stream and definition of capture stay fixed. The goal is to measure how initialization, quantile learning and relationships between alternative joint moves affect closed-loop capture.

### Design

Use two representations. The original MLP scores each of the 16 joint moves independently given its 43 graph-derived features. The GNN uses those features as node inputs. An edge connects two legal pairs differing in exactly one pursuer's move. Two learned layers use each node and its mean neighbor representation, sharing parameters across nodes. The graph describes action alternatives. Maze geometry enters through shortest paths, escape areas and related features. All controllers have central access to both pursuer positions.

For each representation, train five policies.

| Policy suffix | Initialization | Objective |
|---|---|---|
| il | Random | Imitation of the oracle's optimal set plus clipped regret |
| dqn | Random | Scalar Double DQN |
| warm_dqn | Same-seed imitation | Scalar Double DQN |
| qr | Random | Double QR-DQN with 16 quantiles |
| warm_qr | Same-seed imitation | Double QR-DQN with 16 quantiles |

Prefix GNN policies with `gnn_`. In both warm conditions copy the corresponding teacher's scoring network to the advantage stream, scale the output layer by 0.025, and replicate across quantiles if applicable. Within representation the value stream starts identically for matched seeds. Fine-tune all parameters without using oracle labels. All RL methods select the largest legal mean at evaluation. Both imitation policies retain the original episode-local two-logit repeat penalty.

### Training

- Train all 100 models from scratch or from that run's own teachers, seeds 0–9. Fit both imitation teachers per seed for eight epochs on the 24 training layouts and the same oracle labels as the Python imitation experiment. Use the previous AdamW schedule and batch size 512. No validation-based tuning or checkpoint selection.
- Give each RL model two shuffled passes over those 24 maps. Per map and pass use **2,560 actual transitions and 40 updates**, totaling **122,880 transitions and 1,920 updates**. Collect 32 starts at a time using a dedicated random stream paired within seed. If a batch ends early, draw another block. When the budget runs out mid-batch, keep a prefix of the last vector and bootstrap from the actual nonterminal successors. The simulator's real captures and 100-step timeouts have zero continuation value. The number of starts consumed can vary with the policy.
- Keep the [original RL hyperparameters](../four_way/PROTOCOL.md) including potential shaping, discount 0.99, epsilon schedule, replay capacity 16,384, batch size 128, target update every 100 steps of optimization and Adam learning rate 0.0003. The earlier imitation pretraining is an additional cost for the warm conditions.
- Engineering smoke tests use a single original validation layout and a separate output directory. Freeze the final weights and verify all training budgets before test evaluation. Use [the new split](../../maps/phase2/README.md) only for evaluation. Reusing the same procedural generator families limits the generalization claim to new layouts from those families.

### Outcomes

The primary measure is mean capture within 100 steps against P5. Evaluate every policy on the identical 12 maps × 200 starts × 10 seeds. Report sample SD across seeds, map results, seed-paired differences and G4. A seed is a training replicate. Each policy's 24,000 episodes reuse 2,400 map/start combinations. Main comparisons hold two factors fixed while changing the third. Of particular interest is whether GNN warm QR-DQN exceeds GNN warm scalar DQN, and whether GNN warm QR-DQN exceeds MLP warm QR-DQN. Report unsuccessful runs too. Treat the differences as descriptive.

Audit oracle-optimal actions after the episode, including captures following deviations. The oracle minimizes worst-case capture time. The RL objective values discounted success under sampled P5 moves. These objectives can rank choices differently. Raw percentages on this split are not directly comparable to the earlier 15-layout benchmark.
