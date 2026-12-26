# Matched-controls study

This design was fixed before any of its models was trained or evaluated. It follows a critique of the [horizon study](../horizon/PROTOCOL.md) and was written **after** seeing that study's results, so the arms are chosen with hindsight. The new test maps were generated for this study and had not been played by any controller.

## Questions

1. Do the teacher penalty and five-step targets also help QR-DQN and flow matching? The horizon study gave them to the hybrid only.
2. Does the five-step gain come from slow propagation? The original hybrid used one-step targets with 19 target-network refreshes in 1,920 updates, while the median capture takes about 49 moves.
3. Had training converged at 48 batches?
4. Does reinforcement learning improve on the frozen teacher it starts from?
5. Do the rankings hold when P5 sometimes errs, or against another evader?
6. How wide are the intervals once maps are resampled as well as seeds?
7. Can a simple recalibration on validation maps make the capture forecasts usable as probabilities?

## Arms

Three critics (hybrid, QR-DQN, flow) × teacher penalty (off, on) × target span (1, 5), all with a target refresh every 100 updates. That is 12 arms. Two further hybrid arms, `hybrid_fast` and `hybrid_n5_fast`, refresh every 10 updates. Network sizes, initialization scales, potential shaping for QR-DQN and flow, learning rate, batch size, replay size, the penalty weight 0.1 and the temperature 0.05 are those of the horizon study. No setting was tuned here. The teacher penalty for QR-DQN and flow uses their mean return. Their shaping potential depends on the state alone, so it cancels in the softmax. Over a span of m moves the shaped return telescopes to 0.99^(m−1)·captured − φ(first) + 0.99^m·φ(last).

The **frozen teacher** is the same seed's imitation network, played greedily. It is also evaluated with its original repeat penalty of 2.0 (`teacher_repeat`), the setting used in Phase 2. G4 is replayed once per start.

## Training

Ten seeds, CPU, PyTorch 2.11.0. Each run lasts 192 batches of 2,560 transitions and 40 updates, four times the published budget. The first 48 batches repeat the published map order, start streams, exploration and replay streams. Exploration then stays at 0.03 while the run makes six more reshuffled passes over the same 24 training maps. Weights are saved after batch 48 (**published budget**, 1,920 updates) and batch 192 (**long budget**, 7,680 updates). Every 16 batches, greedy play on 100 starts of each of the six [validation maps](../../maps/e3/README.md) gives a learning curve. The curves select nothing. All models are frozen before testing.

## Evaluation

- **New split.** [36 maps](../../maps/controls/README.md), six per family and boundary type, with the first 100 of the 200 frozen starts on each. Opponent P5.
- **Published split.** The horizon study's 12 maps with 200 starts each. Used to place the new arms next to the published table and to check that the CPU port reproduces it.
- **Other evaders.** P5 with a uniformly random legal move at probability 0.05, 0.10 and 0.25 per step (`P5eta`), a random walker (P1) and an evader that flees by path distance (P3). The 120 archived models and G4 on the published split, and the new arms at the long budget on the new split with P5, P5eta:0.1 and P3.
- **Forecasts.** The hybrid's capture probability for its first move. Fit a two-parameter logistic recalibration per model on the six validation maps, then score raw and recalibrated forecasts on the test maps by Brier score and ten-bin expected calibration error. The recalibration never changes a move.

## Analysis

The unit is the capture rate of one seed on one map. Differences are paired on both. The main interval is a two-way percentile bootstrap that resamples seeds and maps independently, with 20,000 draws. Maps are pooled across strata, because resampling the two maps per stratum of the published split would understate map variance. A seeds-only interval with maps fixed is reported next to it for comparison with the horizon study. No interval is adjusted for multiplicity. Contrasts of interest, each at both budgets:

- teacher penalty minus none, and five steps minus one, within every critic
- hybrid minus QR-DQN and hybrid minus flow at matched interventions
- `hybrid_fast` minus `hybrid`, and the five-step gain at each refresh rate
- every arm minus the frozen teacher
- long budget minus published budget within each arm

Call a difference resolved only if its two-way interval excludes zero. An arm is described as converged only if its validation curve is flat over the last quarter of training, judged by the paired change between batches 144 and 192.
