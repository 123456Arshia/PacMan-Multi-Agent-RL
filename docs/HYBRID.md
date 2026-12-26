# Reproducing the hybrid GNN experiment

[Study design](../results/hybrid/PROTOCOL.md) · [Fresh maps](../maps/hybrid/README.md) · [Hybrid critic](../python/hybrid_study/model.py) · [Three learners](../python/hybrid_study/learner.py) · [Runner](../python/hybrid_study/run.py)

## Run in Colab Pro

Open [Pursuit-Hybrid in Colab](https://colab.research.google.com/github/123456Arshia/PacMan-Multi-Agent-RL/blob/main/notebooks/Pursuit-Hybrid.ipynb) or upload the [notebook](../notebooks/Pursuit-Hybrid.ipynb) to Colab. Select **Runtime → Change runtime type → T4 GPU**, save, then choose **Runtime → Run all**. The notebook includes the project snapshot, 10 imitation teachers and all input layouts. It requires no Drive mount. Use of the runtime consumes Colab compute units. The first cell executes a matrix operation on the GPU. Training then checks that gradients, parameters and optimizer moments are stored on CUDA. Simulator transitions, graph features and the oracle auditor run on CPU.

The notebook builds the simulator and runs the unit tests. A smoke run uses the first old validation map and just 128 training transitions for each model. It saves 600 validation episodes separately. The full run uses 30 models and a total of 3,686,400 transitions and 57,600 optimizer steps. The notebook freezes all checkpoints before scoring the 12 new maps, then downloads `Pursuit-Hybrid-results.zip`. The last cell generates the comparison from the raw outcomes. Check that the ZIP digest matches the one printed by the export cell before terminating the VM.

The notebook can resume completed models and map files while its VM persists. A terminated runtime will lose any unexported checkpoints. Each run records runtime versions and source hashes. Different hardware and library versions may change trajectories, especially for nearly tied actions.

The SHA-256 of the embedded source ZIP is `226bd3e3ccb0c5b539e397261a950740c672ee357d9a6b7227a549fac040de41`. This is the version used for the GPU study. The supplementary local checks and plot use the full project.

## Verify the results

From the repository root, fetch the [compressed forecasts](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/hybrid-forecasts.csv.gz) with internet access. The helper restores `results/hybrid/forecasts.csv`. A fresh Colab export already includes the file.

```bash
python3 scripts/fetch_forecasts.py --study hybrid
```

Run the following checks with the Python standard library. The archive verifier checks the source and map hashes, teacher identity, matched schedules and start streams, CUDA checkpoint metadata, training logs and the per-map episode and forecast hashes.

```bash
python3 -B -E -S scripts/hybrid_maps.py --check
python3 -B -E -S scripts/hybrid_check.py --dir results/hybrid
python3 -B -E -S scripts/hybrid_report.py --dir results/hybrid --check
python3 -B -E -S scripts/hybrid_calibration.py --dir results/hybrid --check
python3 -B -E -S scripts/hybrid_diagnostics.py --dir results/hybrid --check
python3 -B -E -S -m unittest discover -s tests -p 'test_hybrid*.py'
```

For a new Colab export, extract the ZIP separately and substitute the path of its `hybrid` directory for `results/hybrid` in the commands. Omit `--check` when running `hybrid_report.py`, `hybrid_calibration.py` and `hybrid_diagnostics.py` for the first time. The raw export contains the primary evidence. The full repository also contains the earlier reference schedules used by the audit. With Matplotlib installed, `python3 scripts/hybrid_figure.py --dir results/hybrid` draws the summary from verified records.

## Local development

Use the [Cython and C++ simulator build](../python/README.md#reproduce-on-a-fresh-machine) and keep the repository's archived teachers and protocols unchanged. On CPU-only systems, use the validation smoke run. For a full run, install a CUDA-enabled PyTorch build compatible with your GPU and driver. The runner exits if CUDA is unavailable for a full study.

```bash
export PYTHONPATH=build/python:python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 -m unittest discover -s python -p 'test_*.py'
python3 -m hybrid_study.run --mode smoke --device cpu
```

On the GPU machine run the following commands. The last four analyze the new run in `runs/hybrid`. The archived results remain separate.

```bash
python3 -m hybrid_study.run --mode smoke --device cuda
python3 -m hybrid_study.run --mode train --device cuda
python3 -m hybrid_study.run --mode evaluate --device cuda
python3 scripts/hybrid_check.py --dir runs/hybrid
python3 scripts/hybrid_report.py --dir runs/hybrid
python3 scripts/hybrid_calibration.py --dir runs/hybrid
python3 scripts/hybrid_diagnostics.py --dir runs/hybrid
```

## How the hybrid chooses a move

The shared GNN represents legal pairs of moves. Each pair has a capture logit and a vector of 100 timing logits. A sigmoid produces capture probability p and a softmax produces probabilities q(k) conditional on capture. The joint law assigns 1 − p to timeout and p q(k) to a win on step k. The action score sums p q(k) × 0.99^(k−1) over k = 1,…,100. The pursuers choose the legal pair with the highest expected discounted return.

At a continuing transition the online network chooses the next pair and the frozen target predicts its law. Each capture probability shifts one step later and overflow goes to timeout. Immediate captures and timeouts give point targets. With target masses m(k), the joint loss is binary cross entropy for the capture event plus the sum of −m(k) log q(k) over positive k. A timeout supplies no conditional timing gradient. The baseline controls keep their original shaped rewards. The hybrid uses terminal outcomes, which are recoverable from the sign of the shaped reward at termination. See [the protocol](../results/hybrid/PROTOCOL.md) for architectural differences.

## Reading the data

- `test_episodes.csv` and `forecasts.csv` share the keys map, seed, policy and start ID. The former includes outcome, steps, oracle quality, first error and revisits. The latter stores the forecast for the chosen first action.
- In a hybrid forecast, z0 holds timeout probability and z1–z100 hold joint masses at the corresponding capture times. QR-DQN and flow use z0–z15 for equally weighted unshaped return values. The other columns are empty. The report integrates squared CDF error over the union of forecast and realized return values to compute CRPS.
- `hybrid_calibration.csv` is an exploratory diagnostic added to the main report. It compares the predicted capture probability to the observed frequency overall, by seed and in ten equal-width bins. Bin i covers [i/10, (i+1)/10), with the upper endpoint included for bin 9. Empty bins are omitted. The Brier score averages squared probability error. Conditional time errors use successful episodes only. These pooled data provide one outcome per initial state and trained model.
- `paired.csv` and `paired_by_seed.csv` compare methods on identical map, start and training seed. The test cases repeat across models. Use seed-level differences for training uncertainty. The results are conditional on these layouts and the common P5 opponent.

The secondary `diagnostics.csv` analysis aggregates recorded training captures by groups of 12 map batches, counts episodes without a deviation through a given step or earlier capture, and compares CRPS with the score for predicting timeout on every start.
