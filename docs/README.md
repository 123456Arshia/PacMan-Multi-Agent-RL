# Guide to the repository

[Overview](../README.md) · [Build and run](GETTING_STARTED.md) · [Experiments and evidence](../results/README.md)

## Start with the latest experiment

Read the [matched-control results](../results/controls/ANALYSIS.md) or [explore the demo](https://123456arshia.github.io/PacMan-Multi-Agent-RL/). One central controller moves two pursuers against a scripted evader for at most 100 moves. The main question is whether reinforcement learning improves on the imitation teacher it starts from. [Definitions](DEFINITIONS.md) explains the evader P5, the oracle, the action graph and the maps.

| Study | What changed | Evidence |
|---|---|---|
| [Matched controls](CONTROLS.md) | Gave three critics the same teacher penalty and five-step targets, trained four times longer, and added the frozen teacher and further evaders | [14 configurations on 36 new maps](../results/controls/ANALYSIS.md) |
| [Finite horizon](HORIZON.md) | Tested six changes separately, including a time input and a penalty for drifting from an imitation teacher | [12 configurations on 12 new maps](../results/horizon/REPORT.md) |
| [Hybrid critic](HYBRID.md) | Estimated capture probability and conditional time to capture | [Three GPU-trained methods](../results/hybrid/ANALYSIS.md) |
| [Flow matching](FLOW.md) | Used a velocity field to transport samples of future return | [Comparison on the Phase 2 split](../results/flow/ANALYSIS.md) |
| [Phase 2](PHASE2.md) | Compared a graph of alternative joint actions with a feature-only network | [Ten methods and ten seeds](../results/phase2/ANALYSIS.md) |

The matched controls also play the finite-horizon test cases. Phase 2 and its flow extension share theirs. Use comparisons within each study for claims about performance.

## Follow one GNN decision

1. The [feature encoder](../python/pursuit/policy.py) represents each legal pair of moves using maze distances and geometry.
2. The [graph network](../python/pursuit/gnn.py) passes messages between alternatives that change one pursuer's move. The [finite-horizon critic](../python/horizon_study/model.py) scores each pair by expected discounted return.
3. The [Cython binding](../python/pursuit/_engine.pyx) sends the chosen pair to the [C++ simulator](../src/sim/game.cpp). All three actors move simultaneously. Landing on the evader or crossing it in a swap counts as a capture.
4. The [evaluator](../python/pursuit/evaluate.py) requests the oracle's optimal-action sets after the episode batch finishes. The [report script](../scripts/horizon_report.py) pairs outcomes by seed, layout and start.

## Earlier C++ learning experiments

1. **Represent the board.** [Maze loading and shortest paths](../src/sim/maze.cpp) define legal moves and distances. The [observation encoder](../src/rl/obs.cpp) can centre the board on each ghost and add a plane of distances to Pac-Man.
2. **Choose moves.** The [network](../src/rl/net.cpp) predicts action values. The [learner](../src/rl/learner.cpp) implements independent DQN, shared DQN and value decomposition. All three use duelling convolutional networks, uniform [experience replay](../src/rl/replay.cpp) and three-step Double DQN targets.
3. **Resolve the step.** The [simulator](../src/sim/game.cpp) moves everyone simultaneously and checks for captures. The [random and distance-based opponents](../src/sim/pacman.cpp) and [minimax opponent](../src/exact/p5.cpp) provide different evasion strategies.
4. **Train or evaluate.** The [trainer](../src/rl/trainer.cpp) collects experience and updates the learner. The [evaluator](../src/rl/evaluate.cpp) runs the policy from fixed starting positions and records episode outcomes.

## How imitation differs

The [simultaneous-game solver](../src/exact/sim_table.cpp) finds the set of optimal joint actions for a given opponent model. The [dataset builder](../src/exact/oracle_data.cpp) samples states and attaches the legal and optimal action sets. [Behaviour cloning](../src/rl/oracle_imit.cpp) maximises the probability assigned to the whole optimal set, so a valid alternative to a demonstrated move still receives credit.

DAgger adds labels for states reached by the learned policy. This tests whether training on its own mistakes helps it recover in later episodes. See the [diagnostic code](../src/rl/imit_diag.cpp) and the [controlled comparison](../results/imitm1/REPORT.md).

## Where to look next

| If you want to … | Open |
| --- | --- |
| Understand the C++ simulator and exact solver | [Tour of the C++ code](CPP.md) |
| Rebuild the numbers or trace a run | [Evidence, checks and history](EVIDENCE.md) |
| Check the equations and modelling assumptions | [Algorithms](ALGORITHMS.md) |
| Inspect the layout split and fixed starts | [Maps](../maps/e3/README.md) · [Test list](../maps/e3/test_set.txt) |
| Run a different configuration | [Command-line programs](../src/app/) · [Configurations](../configs/) · [Scripts](../scripts/) |
| Check rules, exact solutions or learner behaviour | [Tests](../tests/) · [Build instructions](GETTING_STARTED.md) |
| Trace design decisions and contributions | [Research log](RESEARCH_LOG.md) · [Original design](DESIGN.md) · [Architecture](ARCHITECTURE.md) |
| Follow the early work | [Feasibility study](../experiments/2026-11-08_feasibility/README.md) · [First project report](PROJECT_REPORT.md) |
| Check the origin of the historical maze | [Third-party files and credits](../third_party/README.md) |

The first project report covers the single-layout experiment. The [results index](../results/README.md) also covers the later transfer, imitation and fine-tuning studies. This public snapshot omits the original single-agent prototype, the Qt game and interface, and the historical `env_check/` scripts. Older reports refer to the original development environment and commit history. Use the current [build guide](GETTING_STARTED.md) for runnable commands.
