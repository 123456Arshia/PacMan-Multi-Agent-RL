# Finite-horizon GNN study

Freeze this design and the [new test split](../../maps/horizon/README.md) before evaluating any learned policy. The question is whether adding a clock, feasible capture times and a continuing imitation penalty improves capture against P5 within 100 simultaneous moves. The primary method is **horizon_il**. Compare it against **base**, **qr** and **flow** using paired training seeds. Use final checkpoints only. Do not tune on this split.

## Ablations

Each hybrid starts with the [previous hybrid](../hybrid/PROTOCOL.md). The two-layer centralized GNN exchanges messages between legal joint actions differing in one pursuer's move. The value and advantage streams predict capture probability and a conditional distribution over steps 1–100. Initial timing is uniform, with teacher scale 0.20 on the capture logit. Score legal moves by predicted mean unshaped return, where capture at step k pays 0.99^(k−1) and timeout pays zero. Minimize joint cross entropy against the Double DQN target. On a continuing transition, select by the online mean, evaluate with the target network, shift times forward by the realized span and put mass beyond step 100 into timeout. A terminal capture places all mass at its observed step, a timeout at zero. Reuse the actual terminal flags.

| ID | Change to base |
| --- | --- |
| base | Refit the previous one-step hybrid |
| clock | Append moves remaining divided by 100 to each legal action's features and the value stream. Initialize the new weights to zero. |
| nstep | Bootstrap after up to five transitions of the same trajectory. Shorten at termination or the batch cutoff. Bootstrap a live cutoff, even at a shorter span. No off-policy correction within that span. |
| imitate | Add 0.1 times KL from the frozen, same-seed imitation policy to the student's policy. Use softmax over legal teacher logits and student expected returns divided by 0.05. |
| priority | Sample with replacement in proportion to (TV + 0.001)^0.6 using the last pre-update total variation distance between current and target laws. Insert at 1. Weight by inverse sampling probability to a power rising linearly from 0.4 to 1, divided by the batch maximum. |
| calibrate | Add squared error between predicted capture probability and eventual observed capture under exploratory play. Exclude unfinished trajectories from this term. Completed trajectories can overrepresent early finishes. |
| mask | Give zero probability to times beyond the actual remaining moves and renormalize conditional time. A terminal successor has no capture mass. |
| clock_il | Clock and teacher KL |
| horizon_il | Clock, teacher KL and feasible times |
| full | All six individual changes |
| qr | Original warm-started 16-quantile QR-DQN with quantile Huber threshold 0.1 |
| flow | Original warm-started [flow matching](../flow/PROTOCOL.md) with 16 velocity coefficients and four Heun steps |

The six single changes isolate additions to base. The stacked variants test combinations, including the mask increment over clock_il. This is a partial factorial design. QR-DQN and flow matching retain their original potential shaping and initialization scale 0.025. They are whole-method comparisons. The hybrids have 16,426 trainable weights, or 16,554 with clock, and the controls have 10,816.

## Paired training and evaluation

- Fit 12 policies for each seed 0–9 on a single Colab Pro GPU. Each seed reuses its archived GNN imitation teacher. Pretraining used eight epochs on 85,997 examples. The KL term uses the teacher on replay states. No new oracle labels enter training. Neural training and action scoring use CUDA in FP32 with deterministic PyTorch algorithms. C++ simulation, graph features and replay sampling run on CPU.
- Each seed uses two shuffled passes through the 24 original training maps with common start streams, exploration random streams and an independent replay RNG. The epsilon schedule decreases linearly from 0.35 to 0.03 over the first 36 batches and stays there. Behavior determines trajectories and the number of starts used. Prioritized replay changes sampled indices.
- Give each model 48 batches of 2,560 transitions, 40 Adam updates per batch at 0.0003, minibatch size 128, replay capacity 16,384, maximum gradient norm 5 and target refresh every 100 updates. Total per model is 122,880 interactions and 1,920 updates. Check gradients, weights and Adam moments for GPU residency. Freeze all 120 models and logs before evaluating on the new layouts.
- Evaluate greedily without a visit penalty on 12 held-out maps, two per geometry and boundary combination, with 200 common starts on each. Recheck P5 oracle diagnostics and replay scripted G4 once per start. Use the older validation layout for software checks only. The 288,000 learned episodes share 2,400 cases.

## Analysis

Report mean capture, sample standard deviation across seeds, individual seed and map rates, optimal-action selection, revisits and timeouts. Calculate paired differences in percentage points and descriptive two-sided 95% Student t intervals over ten seed differences (9 df). These quantify training variation conditional on this fixed split. Report all contrasts without multiplicity adjustment. Interpret the six single changes, stacks and additional comparisons as exploratory. Do not treat episodes as independent training replicates.

Save forecasts for each first selected move in test_episodes.csv order as little-endian float32 in forecasts.f32, without headers or padding. A hybrid row has timeout mass followed by 100 capture masses. A control row has 16 return estimates with shaping removed by adding the initial potential. Report return CRPS and mean absolute error, and capture Brier score where available. Forecasts are scored against subsequent outcomes of each policy. Lower error can reflect easier-to-predict losses as well as better forecasts. One trajectory per case cannot establish conditional calibration.
