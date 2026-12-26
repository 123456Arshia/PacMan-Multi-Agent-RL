# PacMan-Multi-Agent-RL

**An exact game solver in C++20, and a test of whether reinforcement learning can improve on a policy that imitates it**

[Paper](docs/paper.pdf) · [Results](results/controls/ANALYSIS.md) · [Tour of the C++ code](docs/CPP.md) · [Evidence and checks](docs/EVIDENCE.md) · [Interactive demo](https://123456arshia.github.io/PacMan-Multi-Agent-RL/)

<p align="center"><img src="docs/figures/pursuit.gif" width="900" alt="Two games on the same maze from the same start. On the left, the exact solver's two pursuers close in from both sides and catch the evader on move 55. On the right, the trained teacher's pursuers are still chasing when all 100 moves are used up."></p>

*Two games from the same start. Left: the exact solver catches the evader on move 55. Right: a network that learned from the solver, before any reinforcement learning, runs out of time. This is one example and not an average, chosen because the network fails here. [How it was chosen](docs/EVIDENCE.md#the-animation)*

Two pursuers have 100 moves to catch an evader on a small grid map. Everyone moves at the same time. The evader, [P5](docs/DEFINITIONS.md), is a fixed program that plans for the worst case.

1. A **C++ solver** finds the best pursuit from every position of a map.
2. A graph neural network, the **teacher**, learns to imitate the solver on 24 training maps.
3. **Reinforcement learning** then tries to make the teacher better.

All of them are tested on 36 new maps.

## Does reinforcement learning beat the teacher?

**Not reliably, with the settings we tried.** The best of 14 setups gained 3.0 points. The 95% interval runs from −1.8 to 7.8, so the true gain could be zero. We picked this setup after seeing the results, so the true gain is probably smaller.

The setups combine three learning methods (QR-DQN, flow matching and a hybrid) with two optional changes: a penalty for leaving the teacher's policy, and learning from five moves at a time. Two more setups vary the hybrid. The table shows the longer training, 491,520 moves per run.

| 36 new maps | P5 caught within 100 moves |
|---|---:|
| Exact solver | 100% |
| Best of 14 setups with reinforcement learning | 61.2% |
| Teacher with a simple rule against repeating positions | 60.6% |
| **Teacher alone** | **58.2%** |
| Teacher after QR-DQN training, without further changes | 54.1% |
| Scripted team without learning (G4) | 17.4% |

The solver is a ceiling and not a competitor. It knows P5's rule, and the test maps were chosen so that it can always win in time. The networks see each map for the first time. [All setups](docs/EVIDENCE.md#all-setups)

- **It often did damage.** After the shorter training of the first version, nine of the 14 setups were reliably worse than the teacher. After four times as much, three still were. If P5 makes a random move 10% of the time, the teacher catches it in 99% of games, but models trained without the penalty catch it in only 75% to 83%.
- **It may help in mazes.** There, after the longer training and without the penalty, learning from five moves at a time beat the teacher by 11 to 14 points for all three methods. On the other maps the same setups were 2 to 7 points worse. We noticed this after seeing the results, so it needs a new test.

<p align="center"><a href="paper/figures/controls_factorial.pdf"><img src="paper/figures/controls_factorial.png" width="730" alt="Capture on 36 new maps for three methods with neither change, five-step targets, a teacher penalty or both. No setup is far above the frozen teacher at 58.2 percent."></a></p>

*Each dot is the average of ten training runs. Open dots: 122,880 training moves, as in the first version. Filled dots: four times as many. Two hybrid setups with faster target updates are not shown.*

### Distributional reinforcement learning

All 14 setups predict the whole range of outcomes and not only the average. The hybrid predicts the chance and the time of capture. [How the methods work, and how good their predictions are](docs/EVIDENCE.md#the-three-methods)

This study can't show whether predicting the whole range helps, because it has no method that predicts only the average. In an [earlier study](results/phase2/ANALYSIS.md), QR-DQN beat such a method by 2.0 points, but the difference changed a lot between training runs.

### What the first version got wrong

The [first version of the paper](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/first-version-2026-12-19.pdf), version 1.0.0 of 19 December 2026, reported that two changes to the hybrid raised capture from 38% to 63%: a penalty for leaving the teacher's policy, and information about the time left. The measurements were right, but the comparison left out the teacher. On the same maps it reaches **67.1%** without any reinforcement learning. The changes had mostly prevented damage. The study above includes the teacher and uses new maps. [Full list of corrections](docs/EVIDENCE.md#what-changed-since-version-100)

## The C++ solver

For every position, the solver finds the smallest number of moves in which two pursuers are **certain** to catch the evader, or shows that no plan without random choices can guarantee a capture. It can do this for P5, or for an evader that may move in any way.

- **Fast.** On a map with 203 cells and 8.3 million positions, one Apple M2 core needs about 0.9 seconds for any evader and about 2.6 seconds for P5.
- **Checked.** It agrees with a brute-force solver on all 136,502 positions of six small maps.
- **Parallel.** With OpenMP, four threads are 3.7 times as fast as one on the largest test map, and the result is identical.

The Python learners play every game through the same C++ simulator. [How the solver works](docs/CPP.md)

### Try it

You need a C++20 compiler, CMake and Ninja.

```bash
cmake -S . -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON
cmake --build build/core --parallel 2
build/core/src/app/pm_oracle --map maps/loops_a.txt --cache build/tour \
  --stats-out build/tour/stats.tsv \
  --starts maps/starts/loops_a_test.txt --starts-out build/tour/games.csv
awk -F, '$7 == 1 {n++} END {print n " of 500 games won"}' build/tour/games.csv
```

This builds the C++ code, solves one map and plays 500 games against P5. It ends with `500 of 500 games won`. A few compiler warnings are normal on a Mac. [More commands and tests](docs/GETTING_STARTED.md)

## Limits

- Every model above trained against one evader, P5. We tuned no settings and trained for at most 491,520 moves.
- The test maps are new, but they come from the same three generators as the training maps.
- One controller moves both pursuers, so this is single-agent reinforcement learning. The [early C++ experiments](results/README.md) used multi-agent learners. They caught P5 in 54% to 65% of games on the map they trained on, but in fewer than 1% on average on new maps. That failure led to learning from the solver.

## Who did what

**Arshia Taghavinejad** started and directed the project. It began in July 2023 with a small DQN exercise in C++ for an Advanced Programming course at Amirkabir University of Technology. That exercise follows a widely used Python example and is not part of this repository. In the C++ phase, Arshia chose to make the pursuers the learners, brought the first learning design, asked for the difficulty check that led to two pursuers, and asked for new training maps. For the studies in the paper, Arshia chose the research questions and specified the comparisons.

**AI assistants** wrote code, ran experiments and checks, and helped with figures and writing. Anthropic's Claude wrote the C++ in `src/`, `tests/` and `experiments/` in November 2026: the simulator, the exact solver, the evader, the scripted teams, the neural-network learners and their tests. OpenAI Codex worked on version 1.0.0, and Claude on the final study and this page. The [research log](docs/RESEARCH_LOG.md) records the discussions of the C++ phase.

This is a project report without peer review. The code and results are under the [MIT License](LICENSE), and one historical map has its [own credit](third_party/README.md). To cite the project, use [CITATION.cff](CITATION.cff).
