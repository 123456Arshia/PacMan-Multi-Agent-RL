# Joint pursuit on a graph

Design written before training this policy. This is a development experiment. Earlier analyses of the old policies informed the design. We will use only training and validation layouts in this experiment.

## Question

Can a single learned function that scores pairs of legal moves on a graph transfer to new layouts better than the convolutional imitation policies? Does changing a repeated decision improve capture with the same learned weights?

The archived shared and joint policies rank differently on action accuracy and capture. A specific concern is that independently sensible moves can leave the same escape route open. A second concern is that deterministic choices can repeat. A position repeat alone does not show that an episode will fail, since P5 can break ties differently.

## Policy

1. Represent the current layout by its legal edges and shortest-path distances. Enumerate legal move pairs. For each pair compute symmetric features of the pursuers, including distances before and after moving, separation, overlap, the number of cells and junctions the evader can reach first, and coverage of its possible next cells. Consider every legal evader option including staying. The policy sees neither the actual next move nor P5's preferred moves. It gets no map ID, oracle scores, table, action labels or clock.
2. Apply the same small multilayer perceptron to each pair. This shares weights across layouts, directions and pursuer order. Use the existing action code `a0 + 4*a1`. Mask illegal moves before normalising the scores. Ties go to the lowest legal index. Symmetry is a property of scores, with no guarantee for the tie break.
3. Train on the set of optimal joint moves. Minimise the negative log probability of that whole set plus 0.2 times the expected number of extra oracle steps, clipped at 10 per action. This gives the learner a reason to avoid a costly mistake even if it misses the best move.
4. **Primary policy** subtracts two logits per previous use of the same pair at the same ordered position within this episode. **Greedy control** uses the unmodified scores from the identical checkpoint. Store history separately per start and reset it at episode boundaries. No policy updates during evaluation.

## Evaluation plan

- Use the existing P5 oracle and seed 0 data streams. Generate 2,000 trajectory and 2,000 uniform examples per training layout, excluding the frozen episode starts from trajectory sampling and holding out every tenth trajectory start and uniform draw. Use only rows with holdout flag zero. Train on all 24 training layouts. Keep the fixed validation sets at 2,000 + 2,000 per layout, all held out.
- Five separate initialisations and shuffles, seeds 0 through 4. Use a 64 then 32 hidden-unit MLP with SiLU, AdamW, initial learning rate 0.003, cosine decay to 0.0003, batch size 512, eight epochs. Evaluate the final epoch without selecting a checkpoint on validation. Report every seed.
- Run both policies against the original P5 opponent using the existing simulation library, its 100-step horizon, 200 frozen starts per validation layout and evaluation stream seed 0. Verify the scripted G4 replay on all six layouts against the archived captures and total steps before accepting any comparison. Keep the old validation-selected models as historical references.
- **Primary metric** is the mean P5 capture rate across the six validation layouts, then across seeds. Compare with G4 and both archived distance-input models on those same layouts. Also compare the paired change from the greedy control for each seed. Report between-seed sample standard deviation, individual layout results, optimal actions on fixed states and episode diagnostics. A higher mean than G4 and the archived models is a development win only.
- The archived models used more training examples, a different optimisation budget, two seeds and validation-based checkpoint selection. Historical differences cannot isolate any one change. The greedy comparison isolates the effect of the repeat penalty within this implementation. Test layouts stay outside this development run.
