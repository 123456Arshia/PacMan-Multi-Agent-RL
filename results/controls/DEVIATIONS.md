# Deviations from the protocol

## Training moved from the CPU to one GPU (2026-12-25)

The [protocol](PROTOCOL.md) fixes ten seeds trained on a CPU. A laptop needs several hours for that, so all 140 runs are trained again on a Colab GPU by [a second runner](../../python/controls_study/fleet.py) that stacks the runs of one critic into a single batched model. Arms, seeds, budgets, map order, start files, exploration and replay streams, losses, refresh schedule, snapshots, validation and test maps are unchanged.

**What had been seen.** The change was made while the CPU run was in progress. Its training logs and validation curves for seeds 0–3 had been read, for the hybrid arms and the first QR-DQN arms. The frozen teachers and the twelve archived methods had been played on the published maps. No new model had played any test map, and the 36 new maps had not been played by any controller. Later, one new map (`controls_rooms_b_s7201`) was played once by the frozen teachers, G4 and untrained copies of the teachers, to test the new evaluator.

**Which run is reported.** The GPU run alone, for every arm and seed. CPU runs that finished serve only to check the port. They are not mixed into any table, and the choice does not depend on either run's results.

**How the port was checked.** [The tests](../../python/test_fleet.py) require the simulator to agree move by move, the two collectors to store and sample identical transitions when scores cannot tie, and the two learners to reach the same weights from the same minibatches. Trained networks still differ between the runners. Mathematically tied moves, such as mirrored moves of two pursuers in symmetric positions, are resolved by the last bit of a score, and one different move changes everything after it. The same happens between any two kinds of processor.
