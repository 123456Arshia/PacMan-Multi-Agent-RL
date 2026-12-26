# Reproducing the finite-horizon GNN comparison

[Results](../results/horizon/ANALYSIS.md) · [Protocol](../results/horizon/PROTOCOL.md) · [Map selection](../maps/horizon/README.md) · [Critic and targets](../python/horizon_study/model.py) · [Replay](../python/horizon_study/replay.py) · [Learners](../python/horizon_study/learner.py) · [Runner](../python/horizon_study/run.py)

> **Read this first.** The [matched-control study](../results/controls/ANALYSIS.md) later played the frozen imitation teachers on the same test cases. They captured 67.1%, more than every policy trained here. It also gives the other critics the same interventions and resamples maps in the intervals. This page only explains how to reproduce the original benchmark.

![Benchmark design: 24 training layouts, 12 methods with ten seeds, 12 new layouts from the same generators and 2,400 shared starts](../paper/figures/design.png)

## Explore one matched case

[Open the demo](https://123456arshia.github.io/PacMan-Multi-Agent-RL/) to follow four controllers from the same starting positions. The example is the first start on maze `horizon_maze_b_s6004` for seed 0 where the primary policy captures and the original hybrid times out. This deliberate selection illustrates how trajectories can diverge. Use all 288,000 recorded episodes to compare methods.

For the offline study check, run `python3 -B -E -S scripts/check_study.py` at the repository root. To reconstruct the [example trajectories](../demo/traces.json) from the checkpoints after completing the [Python setup](../python/README.md#reproduce-on-a-fresh-machine), run `python3 scripts/horizon_traces.py --check`. Numerical differences across machines may change near-tied actions.

## Run on Colab Pro

Open [Pursuit-Horizon in Colab](https://colab.research.google.com/github/123456Arshia/PacMan-Multi-Agent-RL/blob/main/notebooks/Pursuit-Horizon.ipynb) or upload the [notebook](../notebooks/Pursuit-Horizon.ipynb) to Colab. Select **Runtime → Change runtime type → L4 GPU**, save, then choose **Runtime → Run all**. The session consumes Colab compute units. The notebook embeds the C++ simulator, Python source, ten teachers, fixed test cases and the study protocol. It needs no Drive mount. The embedded source ZIP has SHA-256 `f99c0aa9550c9d965642fc56b573401d8f9d44575fcbac69483b9bc46feacd0e`.

The first cell checks a matrix operation on CUDA. The notebook builds the simulator, checks the maps and runs the unit tests. Each configuration gets a separate 128-transition software check on seed zero before playing 200 episodes on one old validation map. These 2,400 validation episodes are excluded from the results.

The full study uses up to five independent workers on one GPU. The 120 final models use 14,745,600 training transitions and 230,400 gradient updates in total. Weights, gradients, Adam moments and neural inference run on CUDA. Environment steps, geometry, exploration, replay sampling and oracle diagnostics use the CPU. Training saves one log and checkpoint per model. Evaluation begins only after the runner freezes every final model. Workers then process distinct maps. The runner merges the results in the fixed split order.

The notebook downloads `Pursuit-Horizon-results.zip` and prints its SHA-256. Check the downloaded file against this digest before releasing the VM. If interrupted, rerun on the same VM to reuse completed checkpoints or verified map files. A deleted VM loses all unexported work. The last cell produces a report from the raw results. Hardware or library changes can affect trajectories despite deterministic algorithms.

## Verify the supplied evidence locally

From the repository root, first fetch the [compressed forecasts](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/horizon-forecasts.f32.gz) with internet access. The helper restores `results/horizon/forecasts.f32`. Skip the download when checking a fresh Colab export that already contains this file.

```bash
python3 scripts/fetch_forecasts.py --study horizon
```

The following commands use only the Python standard library. The independent [verifier](../scripts/horizon_check.py) audits teacher and study hashes, training schedules, start streams, CUDA checkpoint tags, transition budgets and every map's reconstructed episode and forecast checksums.

```bash
python3 -B -E -S scripts/horizon_maps.py --check
python3 -B -E -S scripts/horizon_check.py --dir results/horizon
python3 -B -E -S scripts/horizon_report.py --dir results/horizon --check
python3 -B -E -S scripts/horizon_diagnostics.py --dir results/horizon --check
python3 -B -E -S -m unittest discover -s tests -p 'test_horizon*.py'
```

To audit a fresh Colab export, extract it separately and substitute the path of the extracted `horizon` folder for `results/horizon` in the commands above. Omit `--check` on the first run of the report and diagnostics scripts to create the summary files. Keep the full project for the reference training streams and source hashes. To redraw the chart after verification, install Matplotlib and run `python3 scripts/horizon_figure.py --dir results/horizon`.

## Local training and validation

Follow the [Python setup](../python/README.md#reproduce-on-a-fresh-machine) to build the Cython simulator and command-line tools. Keep the archived teachers and their inputs unchanged. A CPU can run the unit and validation checks.

```bash
export PYTHONPATH=build/python:python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 -m unittest discover -s python -p 'test_*.py'
python3 -m horizon_study.run --mode smoke --device cpu
```

For a full run install CUDA-enabled PyTorch. Adjust the worker count to available system RAM, CPU cores and GPU memory. The default is one worker. New training outputs go to `runs/horizon`.

```bash
python3 -m horizon_study.run --mode smoke --device cuda
python3 -m horizon_study.run --mode train --device cuda --jobs 5
python3 -m horizon_study.run --mode evaluate --device cuda --jobs 5
python3 scripts/horizon_check.py --dir runs/horizon
python3 scripts/horizon_report.py --dir runs/horizon
python3 scripts/horizon_diagnostics.py --dir runs/horizon
python3 scripts/horizon_figure.py --dir runs/horizon
```

## How time affects an action

With three moves left, the clock feature is 0.03. The mask removes steps 4–100 from the conditional timing distribution. A candidate with a capture probability of 0.6 and conditional probabilities 0.5, 0.3 and 0.2 has a mean return of 0.6 × (0.5 + 0.3 × 0.99 + 0.2 × 0.99²). The timeout mass is 0.4. The agent selects the legal joint move with the largest predicted mean. The two pursuers use one centralized GNN over 16 joint moves.

All policies use the seed's imitation weights at initialization. The regularized variants also score the replay states with a frozen copy of that teacher. A KL penalty discourages the student's distribution over legal moves from drifting away from the teacher during RL. The teacher has no role during testing. The clock alone changes the model input. The mask alone changes the allowed output times. The combination can therefore reveal whether one helps after adding the other.

## Reading the records

- The [episode log](../results/horizon/test_episodes.csv) has one row per map, training seed, policy and start. A capture on move 100 counts as a win. A blank first error means all moves belonged to the oracle's optimal action sets. Oracle auditing happens after play.
- The uncompressed `forecasts.f32` file is a stream of little-endian float32 values in episode order. Each hybrid row contains 101 probabilities for timeout and steps 1–100. Each control has 16 return estimates with potential shaping removed. Only the first chosen action's forecast was recorded. A clock or mask has its full 100-step horizon at that point.
- The [paired table](../results/horizon/paired.csv) gives policy minus reference in percentage points. A gain is a matched case captured only by the policy. Each training seed contributes one difference over the same 2,400 starts. The [seed table](../results/horizon/paired_by_seed.csv) exposes all ten differences for each comparison.
- The [decision diagnostics](../results/horizon/diagnostics.csv) count episodes without an oracle deviation through a given step or an earlier capture. Rates conditional on a deviation use different episode subsets across methods. Training captures are raw counts under exploration at equal transition budgets.
