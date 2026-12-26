# Conditional flow matching for two-agent distributional RL

This extension reuses the Phase 2 layouts, starting states and seeds. Previous scores are known, so the comparisons are retrospective. Fix the following design before training either flow controller. No tuning or checkpoint selection on these twelve maps.

## Questions

Does a continuous return model improve capture relative to GNN QR-DQN or scalar Double DQN under the same initialization? What effect does starting from a supervised GNN have on the new method? The primary comparison is imitation-initialized flow versus imitation-initialized QR-DQN. Also compare the two flow conditions, their matched scalar baselines and the previous imitation policy.

## Return model

The [joint-action GNN](../../python/pursuit/gnn.py) represents both pursuers centrally. Each legal move pair is a node. Two message-passing layers compare alternatives changing one pursuer's action. The dueling backbone produces 16 numbers for every pair, giving the same 10,816 parameters as the earlier GNN QR critic.

Those 16 numbers now specify velocities at two time points (0 and 1) and eight evenly spaced shaped-return coordinates (−0.75 to 1). Bilinear interpolation defines a continuous velocity field conditioned on the state and joint action. Outside these knots the field takes the nearest boundary velocity. Integrate the field using four Heun steps from time zero to one. At inference the initial particles are the 16 fixed midpoint quantiles of a zero-mean Gaussian with SD 0.2. The deterministic action score is the mean of the transported particles. The particles themselves remain unconstrained and can stray outside the range of possible returns.

1. Use the online mean to select a legal next pair. Generate its 16 successor returns with the lagged target flow, with no gradients.
2. Form one Bellman endpoint per successor particle using the reward plus 0.99 times the particle. For nonterminal rows, project these targets onto [−0.75, 1], a global bound from the shaping potential. Captures and timeouts use only the observed shaped reward.
3. For each endpoint y, independently draw Gaussian source x and uniform time t. Regress velocity at (1−t)x + ty toward y−x using mean squared error. This trains the time-dependent field directly from sampled Bellman endpoints.
4. For a warm start, copy the corresponding GNN imitation teacher into the advantage stream, replicate its readout across the velocity grid and scale it by 0.025. The value stream is initialized as in the random condition. The initial field translates every particle equally for a given action, preserving the teacher's greedy ordering up to numerical ties. Fine-tuning receives no oracle labels.

This is a project-specific implementation of [conditional flow matching](https://arxiv.org/abs/2210.02747) for a discrete joint-action return distribution. Related distributional work includes [Value Flows](https://arxiv.org/abs/2510.07650) and [distributional flow critics](https://arxiv.org/abs/2509.23087). Our loss uses independently drawn sources and bootstrapped endpoints. It does not implement [path-coupled Bellman flows](https://proceedings.mlr.press/v306/xu26ct.html).

## Matched benchmark

Use the [Phase 2 protocol](../phase2/PROTOCOL.md) with ten seeds (0–9) in each of two conditions, gnn_flow and gnn_warm_flow. Each run has 48 batches on the same shuffled 24 training layouts, 2,560 transitions and 40 updates per batch. Keep the simulator, reward shaping, replay, epsilon, learning rate, gradient clipping and target lag fixed. Match data and update budgets, allowing differences in compute per update. Warm starts have the additional cost of the original teacher. Use greedy evaluation without repeat penalties. The archived imitation policy uses an episode-specific penalty.

Evaluate all 20 final models on the same 200 starting positions on each of the 12 Phase 2 maps with a 100-step limit. The unit of training variability is the seed. Report paired gains and losses, mean capture, seed sample SD, G4 and per-map results. Compare to the preserved Phase 2 scores. Each flow condition reuses the same 2,400 starts in its 24,000 episodes.

Also save all 16 particles for the chosen first action, adding back the start potential. Compare these predictions with 0.99 raised to the power of steps minus one on capture and with zero on timeout. Report empirical CRPS, mean prediction versus outcome, spread, interval coverage and out-of-range mass. These diagnostics describe each policy's own realized returns. They cannot establish calibration for repeated independent outcomes at an individual state.
