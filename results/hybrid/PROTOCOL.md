# Hybrid GNN versus QR-DQN and flow matching

Freeze this design before the first learned-policy run on the new test layouts. The earlier Phase 2 and flow studies motivated the design. We will use a separate test set, with no selection of hyperparameters or checkpoints based on these results.

## Questions and comparisons

Measure P5 capture within 100 simultaneous moves. Compare the hybrid with QR-DQN and flow matching separately. Use the paired difference in capture rate across ten seeds, with per-seed and per-map results. Also report the QR versus flow difference. Give exploratory two-sided 95% Student t intervals over ten paired training-seed differences (nine degrees of freedom). These are descriptive, unadjusted and conditional on the sampled maps. A gain on one generator family is exploratory.

For each model save the initial legal action's full forecast. Score discounted return forecasts with empirical CRPS and absolute error of the mean, under each policy's own subsequent behavior. Report forecast means, realized means, mass outside [0, 1] and mass in the open interval between zero and 0.99^99. The latter interval contains no valid positive return. These diagnostics cannot establish conditional calibration from one outcome per policy and start.

## Design

- A central two-layer GNN scores legal pairs of moves. All three policies start from the same archived GNN imitation teacher for each seed 0–9. The teachers used 85,997 examples over eight epochs. No supervised examples enter the RL updates.
- Refit all three on Colab Pro with the same GPU in FP32. The simulator and shortest-path features run on CPU. Verify the device for inference, gradients, parameters and Adam moments. Require CUDA for all full runs. Use the original validation map for the smoke test only.
- The 24 training layouts have two shuffled passes, with the same map order, start streams, exploration schedule and replay sampling indices for each seed. Each model receives 48 batches of 2,560 transitions, 40 Adam updates per batch at 0.0003, replay capacity 16,384, minibatch 128, max gradient norm 5, and target refresh every 100 updates. Episode paths and training starts consumed depend on policy behavior. Budgets match by interactions and updates, with different parameter counts and per-update compute.
- Freeze every final model before evaluation. Use all 12 new [maps](../../maps/hybrid/README.md), two layouts for each combination of maze, rooms or open with bordered or wrapping geometry. Use 200 common starts on each map, the fixed P5 tie stream and greedy decisions without visit penalties. Verify the P5 oracle for every start and replay scripted G4 once. Score all 72,000 learned episodes on the 2,400 unique starting cases. The training seed is the unit for measuring training variability.

## Critics

Every critic uses Double DQN selection, with the legal online mean choosing a successor action and a lagged target evaluating it. Discount is 0.99. The two controls keep the original potential shaping and the 0.025 imitation scale. Their forecasts add the current potential back before scoring.

1. **Hybrid** (16,426 parameters). The network outputs a capture logit and 100 conditional capture-time logits. Initialize timing uniformly and transfer teacher advantage scores with scale 0.20 to the capture logit. The action score is the capture probability times the conditional mean of 0.99^(k−1) for k from 1 to 100. The hybrid models the unshaped law directly. At terminal transitions, positive shaped reward identifies capture on step one and otherwise identifies timeout. Continuing targets shift the selected target's time probabilities forward one step and add overflow to timeout. Minimize the joint cross entropy, combining binary capture loss with the conditional time loss weighted by target capture mass. As in the controls, state features omit elapsed time. The fixed 100-step prediction support approximates remaining time away from the initial state.
2. **QR-DQN** (10,816 parameters). Use 16 midpoint quantiles and pairwise quantile Huber loss with threshold 0.1. Score its 16 estimates as equally weighted samples.
3. **Flow matching** (10,816 parameters). Use the [prior flow design](../flow/PROTOCOL.md), with 16 velocity coefficients, independent conditional flow matching, projection of nonterminal targets and four Heun steps from 16 Gaussian midpoint particles. Score the transported particles without clipping.

The hybrid differs from the controls in output capacity, target parameterization, imitation scale and reward representation. The comparison measures whole methods. It does not isolate the effect of a single design choice.
