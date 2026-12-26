# Evidence, checks and history

[Overview](../README.md) · [Analysis](../results/controls/ANALYSIS.md) · [Definitions](DEFINITIONS.md) · [Data dictionary](DATA.md)

This page holds the detail behind the front page: how the methods work, the full comparison, the commands that rebuild it, and where the numbers come from.

## The three methods

All three are distributional methods. For each pair of moves they predict a whole range of outcomes, and then choose the pair with the best average. The network that makes these predictions is called the *critic*.

The controller scores up to 16 joint moves with a graph network. Each node is one pair of moves, and two nodes are linked when they differ in one pursuer's move. The network does not pass messages between maze cells. It learns about the map from 43 hand-made features per joint move, such as shortest-path distances. [What P5, the oracle and the controllers are](DEFINITIONS.md)

Each run starts from its seed's imitation network. The **teacher penalty** keeps a frozen copy and penalizes the student for departing from it. **Five-step targets** learn from up to five observed moves at a time. With and without each of these two changes, the three methods give 12 setups. Two more hybrid setups update the target network ten times as often, which makes 14.

- **Hybrid.** Predicts the probability of capture and the distribution of capture times. If capture on move $k$ pays $0.99^{k-1}$ and a timeout pays zero, a joint move is scored by $Q(s,a)=p_{\mathrm{capture}}(s,a)\sum_{k=1}^{100}p(k\mid\mathrm{capture},s,a)\,0.99^{k-1}$.
- **QR-DQN.** Predicts sixteen quantiles of the return and learns them with the quantile loss.
- **Flow matching.** Learns a velocity field that moves sixteen fixed points of a normal distribution to sixteen possible returns.

Each method learns from the prediction of an older copy of the network, the *target network*, for a later position. In the hybrid, every predicted capture time moves later by the number of moves played, and anything beyond move 100 counts as a timeout. It is trained with cross-entropy.

**The three methods are not a like-for-like comparison.** They differ in network size, in starting values and in reward. QR-DQN and flow matching get extra reward that depends on the distances to the evader and on the space it can reach first. The hybrid learns only from whether and when a game ends in a capture. A comparison between them therefore tests whole designs, not only the way they predict outcomes.

**Does predicting the whole range help?** This study cannot say, because no setup predicts only the average. In an [earlier study](../results/phase2/ANALYSIS.md) with matched networks that started from the teacher, QR-DQN beat a method that predicts only the average by 2.0 points. It was ahead in eight of ten training runs, but the difference ranged from −6.8 to 10.9 points. The loss used there also [limits that comparison](PHASE2.md#what-changes-in-this-study).

**Are the predictions good?** We checked the hybrid's forecast of a capture at the first move. With both changes and the longer training, it expects a capture in 60.9% of games and gets one in 59.7%. Its Brier score, an average squared error, is 0.233. Always predicting its success rate on the validation maps scores 0.263, which is worse. The main model of version 1.0.0 was far too confident. On the twelve published maps it expected 91.5% and reached 62.9%. [Scores](../results/controls/calibration.csv)

## All setups

Share of games in which P5 is caught within 100 moves, on 36 new maps with 100 starts each. Learned methods have ten training seeds.

- **Shorter training** means 122,880 moves and 1,920 network updates per run, as in version 1.0.0. **Longer training** means 491,520 moves and 7,680 updates. The last column uses the longer training.
- No setting was tuned.
- The **frozen teacher** is the network before any reinforcement learning.

| Setup | Shorter training | Longer training | P5 makes 10% random moves |
|---|---:|---:|---:|
| Exact solver, which knows P5's rule | 100% | 100% | not played |
| **Frozen teacher, no reinforcement learning** | **58.2%** | **58.2%** | **99.1%** |
| Frozen teacher + repeat penalty, no reinforcement learning | 60.6% | 60.6% | 99.2% |
| Hybrid | 33.8% | 47.6% | 75.3% |
| Hybrid + five-step targets | 50.0% | 61.2% | 83.4% |
| Hybrid + teacher penalty | 54.7% | 58.7% | 99.1% |
| Hybrid + both | 56.0% | 59.7% | 99.2% |
| Hybrid, faster target updates | 33.6% | 47.8% | 77.9% |
| Hybrid + five-step targets, faster target updates | 51.7% | 59.8% | 82.9% |
| QR-DQN | 54.3% | 54.1% | 82.0% |
| QR-DQN + five-step targets | 53.6% | 59.9% | 81.7% |
| QR-DQN + teacher penalty | 57.7% | 57.8% | 99.1% |
| QR-DQN + both | 58.2% | 58.1% | 99.0% |
| Flow matching | 50.5% | 51.0% | 80.5% |
| Flow matching + five-step targets | 48.8% | 58.6% | 80.8% |
| Flow matching + teacher penalty | 57.8% | 57.6% | 99.0% |
| Flow matching + both | 57.8% | 58.6% | 99.0% |
| Scripted G4 team | 17.4% | 17.4% | 99.3% |

**The exact solver** was played from 200 starts on each map and caught P5 in [all 7,200 games](../maps/controls/oracle/), including the 3,600 starts used for the other rows. It is a ceiling and not a competitor, because it knows P5's rule and solves each map completely. The [map filter](../maps/controls/README.md) kept only maps on which it can guarantee a capture in time. One of 37 candidates was rejected.

**The repeat penalty** lowers the score of moves to positions already visited in the same game. It needs no training, and its gain of 2.4 points is reliable (1.4 to 3.5). It was not tried on the fine-tuned models, which might also gain from it.

[Analysis](../results/controls/ANALYSIS.md) · [Other evaders](../results/controls/ANALYSIS.md#5-the-ranking-depends-on-the-evader)

**Is any setup reliably better than the teacher?** Not against P5, the evader used in training. The best setup, the hybrid with five-step targets and the longer training, gains 3.0 points (95% interval −1.8 to 7.8). It was picked as the best after seeing the results, so its true gain is probably smaller. After the shorter training, nine of the 14 setups are reliably worse than the teacher. Against the much weaker path-distance evader, which the teacher already catches in 99.2% of games, three setups with the teacher penalty gain 0.1 to 0.3 points and their intervals exclude zero. [All contrasts](../results/controls/contrasts.csv)

**How strong is the evidence?** Intervals resample ten training seeds and all maps. They are not adjusted for multiple comparisons. The study was designed after seeing the first results, and its maps and comparisons were fixed before any new model was tested. Test maps are new instances from the [same three generators](../maps/controls/README.md) as the training maps. A true gain of about 3 points over the teacher remains possible.

## What changed since version 1.0.0

The [first version](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/first-version-2026-12-19.pdf) of 19 December 2026 reported that a teacher penalty and time-aware features raised capture from 38% to 63%. Those measurements stand. The interpretation does not.

- **The teacher was missing.** On the same twelve maps, the untouched teacher captures in **67.1%** of episodes, more than all twelve fine-tuned configurations. The penalty mostly prevented damage that reinforcement learning had done. An [earlier study](../results/phase2/ANALYSIS.md) had already hinted at this. On twelve other maps, the teacher with the repeat penalty caught P5 in 66.3% of games, and its best fine-tuned version in 62.2%.
- **The comparison was uneven.** QR-DQN and flow matching had received neither the penalty nor five-step targets. With equal treatment the hybrid critic has no advantage.
- **Time features did not help.** The time input changed capture by 0.1 points (−4.3 to 4.7).
- **Training had stopped early.** Eight of 14 configurations gained 3.7 to 14.2 points from longer training.
- **Intervals did not cover differences between maps.** With maps resampled too, the lead over flow matching runs from −0.3 to 19.1 points and is no longer established.
- **The credits were incomplete.** The first version named only OpenAI Codex. Anthropic's Claude had written the C++ code in November 2026. [Who did what](../README.md#who-did-what)

## The animation

The [animation on the front page](figures/pursuit.gif) shows two games on the map `controls_maze_b_s8201` from the same start, against P5.

- **Left.** The exact solver catches P5 on move 55, exactly the number of moves it guarantees from this start. When several moves are equally good, it plays the one with the lowest number.
- **Right.** The teacher with training seed 0, without the repeat penalty, uses up its 100 moves.

**How the example was chosen.** The map was picked by eye for its shape, before either replay was seen. Of the six bordered mazes, it is also the one where this teacher's result is closest to its average: it catches P5 in 63 of 100 games there, and in 56.8% of games on all 36 maps. The start is the first one on the map where it runs out of time. So the example shows a failure on purpose. On this start, nine of the ten teachers run out of time, and the best fine-tuned setup catches P5 with eight of its ten seeds.

[Recorded moves](figures/pursuit.json) · [Script that draws and checks the animation](../scripts/pursuit_figure.py) · [Script that replayed the games](../scripts/pursuit_replay.py)

## Rebuild the numbers

These checks rebuild the tables from the logged episodes and verify maps and file digests. They need only Python 3.11 or later. Run them from the repository root.

```bash
python3 -B -E -S scripts/check_study.py
python3 -B -E -S scripts/opening_outcomes.py --check
python3 -B -E -S scripts/build_demo.py --check
python3 -B -E -S scripts/controls_maps.py --check
python3 -B -E -S scripts/controls_guarantees.py --check
python3 -B -E -S scripts/paper_tables.py --check
python3 -B -E -S scripts/pursuit_figure.py --check
```

With NumPy installed, `python3 scripts/controls_report.py --check` rebuilds every matched-control table from 5,232,000 archived episodes.

The benchmark of version 1.0.0 has a full audit of its checkpoints, schedule, forecast stream and per-map hashes. Its raw forecast files are [release assets](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/tag/v2.0.0). The installer checks the decompressed SHA-256 before writing each file.

```bash
python3 scripts/fetch_forecasts.py --study horizon
python3 scripts/horizon_check.py
python3 scripts/horizon_report.py --check
python3 scripts/horizon_diagnostics.py --check
```

The [verification workflow](../.github/workflows/verify.yml) runs the offline checks, the synthetic tests, all C++ simulator tests, and all exact-solver tests except three slow ones. On pushes to the main branch of the public repository it also downloads the archived forecasts and repeats the full audit.

To retrain, follow the guide for the [matched controls](CONTROLS.md) or the [benchmark](HORIZON.md). Each has a self-contained notebook, [Pursuit-Controls](../notebooks/Pursuit-Controls.ipynb) and [Pursuit-Horizon](../notebooks/Pursuit-Horizon.ipynb). The matched controls used one NVIDIA T4 and the benchmark one NVIDIA L4, both on Google Colab.

## Where to look

| To inspect | Start here |
|---|---|
| Protocols and map selection | [Matched controls](../results/controls/PROTOCOL.md), [deviations](../results/controls/DEVIATIONS.md) and [maps](../maps/controls/README.md) · [Benchmark](../results/horizon/PROTOCOL.md) and [maps](../maps/horizon/README.md) |
| C++ simulator and exact solver | [Tour of the C++ code](CPP.md) · [Cython interface](../python/pursuit/_engine.pyx) |
| Network and learning | [Action graph](../python/pursuit/gnn.py) · [Matched configurations](../python/controls_study/learner.py) · [GPU trainer](../python/controls_study/fleet.py) · [Benchmark critic](../python/horizon_study/model.py) |
| Run provenance | Matched controls: [metadata](../results/controls/run.json), [freeze manifest](../results/controls/frozen.json), [weights](../results/controls/models/) · Benchmark: [metadata](../results/horizon/run.json), [freeze manifest](../results/horizon/frozen.json), [weights](../results/horizon/models/) |
| Replication | [Setup and tests](../python/README.md) · [Notebook collection](../notebooks/) · [Paper and figure build](../paper/README.md) |

## History of the project

The project started with a single-layout deep Q-learning experiment. Later work studied transfer, oracle imitation, recovery from errors, graph representations and return distributions. Test splits changed across stages. The [experiment index](../results/README.md) identifies each benchmark and its controls.

1. [Convolutional imitation](../results/imit/REPORT.md) and [why action accuracy differed from capture](../results/imitation_gap/REPORT.md)
2. [Geometry features](../results/graph_policy/REPORT.md) and [four learning methods](../results/four_way/REPORT.md)
3. [Joint-action graph networks](../results/phase2/ANALYSIS.md) and [flow matching](../results/flow/ANALYSIS.md)
4. [Original hybrid](../results/hybrid/ANALYSIS.md) and [finite-horizon ablations](../results/horizon/ANALYSIS.md)
5. [Matched controls and the frozen teacher](../results/controls/ANALYSIS.md)

Version 2.0.0 starts a new Git history, and the development history is kept separately. The first paper is still available as a [release file](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/first-version-2026-12-19.pdf), with the author's contact line removed. Its link to release v1.0.0 no longer works. The forecast files are now in release v2.0.0. Some older reports mention commit numbers, folders and a Qt game of the development project that are not in this repository. This version includes the independent simulator and a [credited historical map](../third_party/README.md).

## Open questions

- Do five-step targets help in mazes? With the longer training and no teacher penalty, they beat the teacher in the 12 new mazes by 11 to 14 points for all three methods. On maps with rooms or open areas, the same setups were 2 to 7 points below it. This was noticed after seeing the data.
- Would a weaker or fading penalty let the student improve while still protecting it?
- How do these controllers fare against an evader that adapts to them?
