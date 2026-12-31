# Catching Pac-Man on Unseen Maps

[![Verify study](https://github.com/123456Arshia/catching-pacman-unseen-maps/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/123456Arshia/catching-pacman-unseen-maps/actions/workflows/verify.yml)

[Paper (PDF)](paper.pdf) · [Demo of the earlier 12-map benchmark](https://123456arshia.github.io/catching-pacman-unseen-maps/) · [Results](results/README.md) · [Code](code/) · [Run guide](GUIDE.md) · [Release v3.0.1](https://github.com/123456Arshia/catching-pacman-unseen-maps/releases/tag/v3.0.1)

**Does reinforcement learning (RL) help two pursuers catch an evader on unfamiliar maps after they learn to imitate an exact solver?**

On 36 unseen maps, the best of 14 fine-tuning configurations caught the evader in **61.19%** of games, compared with **58.20%** for the frozen imitation policy. The gain came from mazes. The same policy lost ground in rooms and open arenas, so the study found **no consistent improvement across layouts**.

## How the comparison works

In the main study, **one controller chooses both pursuers’ moves** against a scripted evader. A graph neural network (GNN) learns to rank move pairs from 85,997 examples labelled by an exact solver. For each training seed, we freeze one copy as the teacher and fine-tune others with one of three distributional RL critics. Every policy gets the same starting positions and 100 moves to make a capture.

![An oracle labels moves on 24 maps. A GNN imitates it. The frozen teacher and 14 variants using hybrid, QR-DQN or grid flow critics play paired games on 36 unseen maps across 10 seeds and 100 starts per map.](code/demo/architecture.svg)

**Research contribution.** Arshia Taghavinejad directed the study, chose generalization to unseen maps as the main question, and specified the comparisons and evaluation scope, including tests on layouts without border walls.

The study evaluates existing methods under matched training budgets. It introduces no general-purpose RL algorithm.

## Where the gain came from

| Unseen layouts | Greedy teacher captures | Five-step hybrid captures | Difference |
|---|---:|---:|---:|
| Mazes | 5,991 | 7,628 | +13.64 pp |
| Rooms | 8,055 | 7,860 | −1.63 pp |
| Open arenas | 6,906 | 6,539 | −3.06 pp |
| **All 36 maps** | **20,952** | **22,027** | **+2.99 pp** |

Each family contributed 12,000 paired games. Games share maps and training seeds, so we resampled both to estimate uncertainty. The nominal 95% interval for the overall gain was **−1.76 to +7.84 percentage points**. Accounting for selection among 14 configurations widened the approximate interval to **−3.5 to +9.5 points**.

Two changes to the comparison show how much the result depends on the baseline and the opponent.

- **Discourage repeated moves.** Penalising the teacher for choosing the same move pair again in the same position raised its [capture rate](results/capture.csv) from 58.2% to **60.6%** without retraining. The unchanged hybrid reached **61.2%**.
- **Let the evader move randomly 10% of the time.** On the same 36 maps, the [ranking reversed](results/evaders.csv). The greedy teacher caught the evader in **99.1%** of games and the five-step hybrid in **83.4%**.

[Compare all controllers](results/capture.csv) · [Inspect paired estimates](results/contrasts.csv) · [See when the hybrid caught up](results/README.md#when-did-the-hybrid-catch-up)

## Same opening, two policies

![Two pursuers chase the same scripted evader. The exact solver catches it on move 55, while the imitation teacher reaches the 100-move limit.](code/demo/pursuit.gif)

This example was chosen to show where imitation can fail. It compares the solver with the teacher. [Inspect the teacher’s move scores](code/demo/teacher_decisions.ipynb) or [replay four policies](https://123456arshia.github.io/catching-pacman-unseen-maps/) from the separate 12-map benchmark.

## Verify the evidence

Run this from the repository root with Python 3.11. The nine offline checks use only the standard library.

```bash
python3.11 code/prepare.py && python3.11 -B code/scripts/verify_all.py --stdlib
```

The [run guide](GUIDE.md) covers the full statistical checks, local demo, C++ tests, model replay and training. The [evidence archive](results/evidence.zip) contains the maps, configurations, checkpoints and recorded games.

| Research step | Implementation |
|---|---|
| Define the game and compute optimal moves | [Simulator](code/src/sim/game.cpp) · [Simultaneous solver](code/src/exact/sim_table.cpp) · [Oracle labels](code/src/exact/oracle_data.cpp) |
| Train the imitation policy | [Graph network](code/python/pursuit/gnn.py) · [GNN training](code/python/pursuit/phase2.py#L179-L183) · [Imitation loss](code/python/pursuit/policy.py#L96-L102) |
| Fine-tune and evaluate | [Critics and targets](code/python/controls_study/learner.py) · [Training loop](code/python/controls_study/fleet.py) · [Evaluator](code/python/controls_study/evaluate.py) |
| Estimate uncertainty | [Paired comparisons](code/scripts/controls_report.py) · [Selection analysis](code/scripts/paper_selection.py) |

## Citation

Arshia Taghavinejad. [*Catching Pac-Man on Unseen Maps: Does Reinforcement Learning Improve on Imitation?*](paper.pdf) Research preprint, 2026.

[Citation metadata](CITATION.cff) · [MIT license](LICENSE) · [Third-party notices](code/third_party/README.md)
