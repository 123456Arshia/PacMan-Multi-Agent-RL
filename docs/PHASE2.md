# Graph-Based Multi-Agent Distributional Reinforcement Learning

[Study protocol](../results/phase2/PROTOCOL.md) · [Held-out maps](../maps/phase2/README.md) · [GNN](../python/pursuit/gnn.py) · [Double DQN and quantile updates](../python/pursuit/rl.py) · [Runner](../python/pursuit/phase2.py)

## What changes in this study

The two pursuers act together. A node represents a legal pair of moves. An edge connects pairs that differ in just one pursuer's move. Two rounds of learned message passing let a pair use information from alternatives involving either pursuer. The GNN and the MLP start from the same 43 geometric features. Maze cells themselves are not the nodes of this network.

| Controller | Feature MLP | Action graph GNN |
|---|---|---|
| Imitation with a repeat penalty | il | gnn_il |
| Scalar Double DQN | dqn | gnn_dqn |
| Imitation → scalar Double DQN | warm_dqn | gnn_warm_dqn |
| Quantile Double DQN | qr | gnn_qr |
| Imitation → quantile Double DQN | warm_qr | gnn_warm_qr |

All 80 RL runs have the same interaction and update budgets. Each warm run transfers its own seed's teacher into the advantage stream, preserving the greedy ranking. The teacher remains unchanged. Both Q learners train all model parameters using sampled transitions. The quantile method learns 16 estimates for each action and acts on their mean. Each of the 20 teacher runs uses the original supervised objective.

**A limit of the scalar comparison.** The scalar Double DQN uses a Huber loss with threshold 0.1. When its targets vary by more than about 0.1, this loss does not aim exactly at the mean return. We did not retrain with another threshold, so we do not know how much this affects the comparison with the quantile method. The same setting was used in the [four-method study](../results/four_way/REPORT.md).

## Run on Colab Pro

Open [Pursuit-Phase2 in Colab](https://colab.research.google.com/github/123456Arshia/PacMan-Multi-Agent-RL/blob/main/notebooks/Pursuit-Phase2.ipynb) or upload the [notebook](../notebooks/Pursuit-Phase2.ipynb) to Colab. Choose **Runtime → Run all**. The source ZIP is embedded. A high-RAM CPU runtime allows several seeds to run at once. The notebook measures available CPUs and memory, builds the original simulator, runs the unit tests and checks map integrity. Each completed model and test layout is saved on the VM. An interrupted stage can resume on the same VM. Download the results ZIP before deleting the runtime. The code never mounts your Drive.

The complete run requires 9,830,400 RL training transitions and 153,600 optimizer updates plus imitation training. Evaluation produces 240,000 learned-policy episodes on 2,400 unique starts, plus one G4 replay of all 2,400 starts. The summary reports the sample SD across ten training seeds. The paired differences compare matched training seeds and starting positions.

## Local reproduction

For training and replay, run the setup under [Python experiments](../python/README.md#reproduce-on-a-fresh-machine) first. All files for checking the archived Phase 2 results are included in this repository. For an independent check of the frozen maps, use the first command below. A smoke run fits small models and exercises the full interface on an old validation map. Its output cannot pass the full benchmark verifier.

```bash
python3 scripts/phase2_maps.py --check
python3 -m pursuit.phase2 --mode smoke --jobs 1
python3 -m pursuit.phase2 --mode train --jobs 3
python3 -m pursuit.phase2 --mode evaluate --jobs 3
python3 scripts/phase2_check.py --dir runs/phase2
```

Training uses only the original 24 training layouts. The evaluator requires the complete training log and all final weights for every seed. Hashes bind them to the source, protocol and input definitions. Repeated calls reuse complete model checkpoints and complete layout shards. Keep the same source and runtime versions when resuming. The recorded environment in `run.json` identifies the Python, NumPy and PyTorch versions used for the run.

## Check a downloaded run

Extract `Pursuit-Phase2-results.zip` into an empty location and point the following standard-library commands at its `phase2` directory. Run from the source tree that matches the study. These checks do not deserialize the network weights.

```bash
python3 scripts/phase2_maps.py --check
python3 scripts/phase2_check.py --dir /path/to/phase2
python3 python/pursuit/phase2_report.py --check --dir /path/to/phase2
```

The verifier recomputes all output tables from the individual episodes and rejects missing or duplicated combinations of policy, training seed, map and start. The main comparisons are warm GNN QR-DQN against warm GNN scalar DQN and against warm MLP QR-DQN. Use those comparisons to separate the effects of the quantile objective and message passing. Raw scores from the earlier benchmark refer to other layouts.

## Stored run and platform check

The [analysis](../results/phase2/ANALYSIS.md) uses the Colab archive. From the repository root, verify the results directly with the first two standard-library commands. The third redraws the figure with Matplotlib installed. The last replays all ten saved policies twice on one seed and one layout with the local engine, reporting any differences from Colab.

```bash
python3 scripts/phase2_maps.py --check
python3 scripts/phase2_check.py --dir results/phase2
python3 scripts/phase2_figure.py --dir results/phase2
python3 scripts/phase2_replay.py --dir results/phase2 --seed 0 --map-index 0 --repeat 2
```

The archive verification uses exact integer counts. Running the neural controllers on a different CPU or software stack can change a small number of decisions. See [the Mac replay](../results/phase2/mac_replay.csv) for the checks performed here.
