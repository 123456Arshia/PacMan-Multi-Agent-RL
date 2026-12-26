# Python pursuit experiments

**Matched controls** give three critics the same [teacher penalty and five-step targets](controls_study/learner.py) and compare them with the frozen teacher. A [GPU trainer](controls_study/fleet.py) runs all seeds of one critic as a single batch and plays their games in a [multithreaded C++ simulator](controls_study/fleet.hpp). [Reproduce](../docs/CONTROLS.md) · [Results](../results/controls/ANALYSIS.md)

**Finite-horizon GNN** adds a [remaining-time input, legal timing support and teacher penalty](horizon_study/model.py), a [trajectory replay buffer](horizon_study/replay.py) and [twelve matched configurations](horizon_study/learner.py). [Run the Colab study](../docs/HORIZON.md) · [Inspect results](../results/horizon/ANALYSIS.md)

**Hybrid GNN** estimates capture probability and conditional time to capture. The [CUDA benchmark](../docs/HYBRID.md) compares it with imitation-initialized QR-DQN and flow matching on [12 new layouts](../maps/hybrid/README.md). [Critic](hybrid_study/model.py) · [Training](hybrid_study/run.py) · [Report](../results/hybrid/REPORT.md)

**Flow matching** adds a [GNN distributional critic](flow_study/model.py) with random or imitation initialization. See the [training and verification guide](../docs/FLOW.md) and the [ten-seed results](../results/flow/ANALYSIS.md).

**Phase 2** adds a [ten-seed comparison on twelve new layouts](../docs/PHASE2.md), including [message passing](pursuit/gnn.py) over alternative joint actions and imitation-initialized scalar Double DQN. Use the same simulator build below. The [runner](pursuit/phase2.py) trains all models and freezes the complete set before evaluation.

[Four-method comparison](../results/four_way/REPORT.md) · [RL protocol](../results/four_way/PROTOCOL.md) · [Imitation design](../results/graph_policy/DESIGN.md) · [Imitation results](../results/graph_policy/REPORT.md)

## Verify archived outcomes

Run the study check from the repository root. It uses the Python standard library to rebuild seven tables and 34 paired comparisons from 288,000 episodes.

```bash
python3 -B -E -S scripts/check_study.py
```

The full forecast checks for [horizon](../docs/HORIZON.md#verify-the-supplied-evidence-locally), [hybrid](../docs/HYBRID.md#verify-the-results) and [flow](../docs/FLOW.md#check-the-recorded-results) require their release files. Use `python3 scripts/fetch_forecasts.py` to download all three, or append `--study horizon`, `--study hybrid` or `--study flow` to select one.

These offline commands check the earlier graph-imitation and four-method experiments using the Python standard library.

```bash
python3 python/pursuit/report.py --check
python3 python/pursuit/compare_report.py --check
python3 python/pursuit/returns.py --check
```

## What runs in Python

- [rl.py](pursuit/rl.py) implements scalar Double DQN, QR-DQN and imitation initialization. [rl_train.py](pursuit/rl_train.py) collects episodes, maintains replay buffers and trains the joint controllers. [compare_eval.py](pursuit/compare_eval.py) evaluates every controller on the same starts.
- [compare_report.py](pursuit/compare_report.py) checks hashes, training logs, episode coverage, oracle start times, G4 and imitation replays. [returns.py](pursuit/returns.py) compares return forecasts to observed outcomes.
- [policy.py](pursuit/policy.py) computes 43 graph features for every legal pair of moves, evaluates the network, computes the training loss and maintains episode-local visit counts.
- [data.py](pursuit/data.py) prepares oracle examples, checks metadata and applies the training holdout flags. [train.py](pursuit/train.py) implements the five training runs in CPU PyTorch.
- [evaluate.py](pursuit/evaluate.py) runs policies, verifies G4 replay, and scores actions after each batch of episodes. [report.py](pursuit/report.py) checks archived data and rebuilds the summary tables. [figure.py](pursuit/figure.py) optionally regenerates the figure with Matplotlib 3.7.1.
- [The Cython binding](pursuit/_engine.pyx) calls the original C++ simulator, P5, G4 and oracle auditor. The existing `pm_oracle` executable generates labels. Python gets the graph and positions before choosing moves. The policy has no reference to the opponent's internal table or the auditor. The original simulator source is unchanged.

## Reproduce on a fresh machine

Use a Bash-compatible shell, Python 3.11, CMake 3.22+, Ninja and a C++20 compiler. The earlier local studies used macOS arm64, Apple Clang 21, CMake 4.4.1 and Python 3.11.5. The [pinned Python dependencies](requirements.txt) include PyTorch, NumPy and Cython. The C++ build supplies the simulator and solver. The Python wheel supplies PyTorch. For the GPU studies, see the dedicated Colab guides above.

```bash
python3.11 -m venv build/graph_env
source build/graph_env/bin/activate
python -m pip install -r python/requirements.txt
cmake -S . -B build/imit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
cmake --build build/imit --target pm_oracle pm_starts --parallel 2
python python/build_engine.py
export PYTHONPATH=build/python:python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s python -p 'test_*.py'
```

In a new shell, reactivate the environment and restore the module search path and thread limits.

```bash
source build/graph_env/bin/activate
export PYTHONPATH=build/python:python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m unittest discover -s python -p 'test_*.py'
```

## Four-method comparison

The [protocol](../results/four_way/PROTOCOL.md) fixes five seeds, 24 training layouts and 1,536 interaction episodes per RL run. All methods use CPU PyTorch and the original simulator. Run the setup above first. Reduce `--jobs` to 1 on a smaller machine.

### Replay the saved policies

This uses the frozen imitation and RL weights and regenerates evaluation data in `runs/four_way/`. It checks the simulator against the earlier evaluation. On the reference machine the following comparisons also check every byte of the episode, fixed-state and G4 files. Other numerical libraries can produce small differences.

```bash
for split in val test
do
  python3 -m pursuit.compare_eval --split "$split" --jobs 3 --models results/four_way/models || exit 1
  for table in episodes fixed g4
  do
    cmp "runs/four_way/${split}_${table}.csv" "results/four_way/${split}_${table}.csv" || exit 1
  done
done
```

### Retrain and evaluate

The first two commands regenerate the training data, retrain five imitation policies in a temporary directory and compare their tensors exactly with the archived teachers. They are optional for RL training, which always takes its initial weights for `warm_qr` from the frozen archive. The scalar and scratch QR models start from random weights. Each later command writes under `runs/`, replacing previous local outputs of the same name. The published files in `results/` stay unchanged.

```bash
python3 -m pursuit.data
python3 -m pursuit.verify_imitation
python3 -m pursuit.rl_train --jobs 3
(cd runs/four_way && shasum -a 256 -c ../../results/four_way/starts.sha256)
python3 -m pursuit.compare_eval --split val --jobs 3
python3 -m pursuit.compare_eval --split test --jobs 4
python3 python/pursuit/compare_report.py --dir runs/four_way
python3 python/pursuit/returns.py --dir runs/four_way
```

Training generates 240 small start files with `pm_starts`. The checksum command verifies their order, IDs and positions against this study. The evaluator reuses the existing validation and benchmark start files. The summary command requires both splits, the training logs and the same model checkpoints. To redraw the figure with Matplotlib 3.7.1 installed, run `python3 python/pursuit/compare_figure.py --dir runs/four_way`.

## Original graph imitation study

### Validation and training

To reproduce the archived validation comparison, run the saved models on all six layouts. The command prepares validation labels if needed. After that, compare the per-start outputs on the reference platform.

```bash
python3 -m pursuit.evaluate --saved
cmp runs/graph_policy/episodes.csv results/graph_policy/val_episodes.csv
```

To train new models and evaluate both variants, run the following in order.

```bash
python3 -m pursuit.data
python3 -m pursuit.train
python3 -m pursuit.evaluate
```

Model selection is fixed at epoch eight. Local runs write to the ignored directory `runs/graph_policy/` and replace earlier local files there. The saved models in [results/graph_policy/models](../results/graph_policy/models/) remain untouched. Each layout's cache contains the exact table used to generate labels. The complete run used about 0.9 GiB of cache. Repeating training on different hardware or with other numerical libraries can change the learned policies.

### Reproduce the frozen benchmark

The following command verifies the archived weight and policy checksums and uses only those weights for the benchmark. It generates the eligible test state sets and runs just the primary policy. Keep future model development on validation data.

```bash
python3 -m pursuit.evaluate --benchmark
cmp runs/graph_policy/test_episodes.csv results/graph_policy/test_episodes.csv
```

The local validation files `episodes.csv`, `fixed.csv` and `g4.csv` correspond to the archived files with a `val_` prefix. Benchmark files retain the `test_` prefix in both directories.

The original `results/imit` archive is read-only throughout. To rebuild the archived graph-imitation tables, run `python3 python/pursuit/report.py` without `--check`. The summary script reads `results/graph_policy`, so fresh local runs never change the published comparisons automatically.
