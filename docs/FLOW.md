# Reproducing the GNN flow experiment

[Study design](../results/flow/PROTOCOL.md) · [Results](../results/flow/ANALYSIS.md) · [Velocity field and RL update](../python/flow_study/model.py) · [Runner](../python/flow_study/run.py)

## What the controller learns

A central GNN scores legal action pairs for two pursuers. For each pair it predicts the velocities at the corners of a grid with eight return coordinates and two times. The value of this field between grid points comes from bilinear interpolation. A four-step Heun solver transports 16 fixed Gaussian quantiles. During play the team chooses the legal pair with the highest mean transported return. Sampling from the initial Gaussian grid is deterministic during evaluation.

Training uses replay and a lagged target network. The online flow selects a legal successor pair by its mean. The target flow supplies the successor returns for the Bellman update. Continuing targets are clipped to the global shaped-return range. A terminal endpoint is the immediate shaped reward. For each resulting endpoint $y$, sample independent $x$ from a zero-mean Gaussian with standard deviation 0.2 and $t$ uniformly on $[0,1]$. Fit the field using

$$
L(\theta) = \mathbb E\left[ \left(v_\theta((1-t)x+ty, t \mid s,a)-(y-x)\right)^2 \right].
$$

The loss trains a conditional return distribution. It does not require backpropagation through the solver. The solver is used to produce action scores and Bellman samples. Mean-based control is risk neutral. The implementation is specific to this project.

- `gnn_flow` initializes the network randomly.
- `gnn_warm_flow` loads the same seed's GNN imitation weights into the advantage network. This initialization preserves its initial greedy ranking up to numerical ties. Subsequent gradient steps use only transitions.
- Both configurations take 122,880 transitions and 1,920 Adam updates per seed. The combined training budget is 2,457,600 transitions and 38,400 updates. The warm configuration also depends on the ten archived teachers.

## Check the recorded results

From the repository root, fetch the [compressed forecasts](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/flow-forecasts.csv.gz) with internet access. The helper restores `results/flow/forecasts.csv`. A fresh Colab export already includes the file.

```bash
python3 scripts/fetch_forecasts.py --study flow
```

The following commands use only the Python standard library. They check the map split, verify training inputs, recompute comparisons and forecasts, and run the analysis tests.

```bash
python3 scripts/phase2_maps.py --check
python3 scripts/flow_check.py --dir results/flow
python3 scripts/flow_report.py --dir results/flow --check
python3 scripts/flow_forecasts.py --dir results/flow --check
python3 -m unittest discover -s tests -p 'test_flow*.py'
```

To regenerate the figure, install Matplotlib 3.7 or newer and run `python3 scripts/flow_figure.py`. To verify a raw download, unzip `Pursuit-Flow-results.zip` into a separate folder. Replace `results/flow` above with the extracted `flow` directory. Omit `--check` the first time you run the report and forecast scripts to create the derived files. They use the archived Phase 2 controls from the full project.

## Repeat on Colab Pro

Open [Pursuit-Flow in Colab](https://colab.research.google.com/github/123456Arshia/PacMan-Multi-Agent-RL/blob/main/notebooks/Pursuit-Flow.ipynb) or upload the [notebook](../notebooks/Pursuit-Flow.ipynb) to Colab. Choose **Runtime → Change runtime type → CPU** and enable **High-RAM**. Then choose **Runtime → Run all**. The notebook embeds the frozen project subset with the ten teachers. It checks the source hash, builds the simulator, verifies the maps, runs tests, trains twenty models and freezes their weights before evaluating. Completed models and map outputs can be reused while the same VM is available. Save the downloaded ZIP before terminating the session. No Drive mount is needed.

The snapshot SHA-256 is `aaf5c569ed9267ffa8a7fce3465e557125a6816c3c9c7cba1d2bcecb61bb4656`. The notebook uses CPU PyTorch with one thread per worker, as in Phase 2. Numerical differences across systems can change near-tied actions and subsequent trajectories. For the reported rates, use the recorded Colab outcomes.

## Run locally

Follow [the simulator and Python setup](../python/README.md#reproduce-on-a-fresh-machine) first. Keep the original `results/phase2` directory and the source files listed in the checksum manifest unchanged. A smoke run exercises both controllers with a tiny training budget and 400 validation episodes. It writes to `runs/flow_smoke` and takes no part in the comparison.

```bash
python3 -m flow_study.run --mode smoke --jobs 1
python3 -m flow_study.run --mode train --jobs 3
python3 -m flow_study.run --mode evaluate --jobs 3
python3 scripts/flow_check.py --dir runs/flow
python3 scripts/flow_report.py --dir runs/flow
python3 scripts/flow_forecasts.py --dir runs/flow
python3 scripts/flow_figure.py --dir runs/flow
```

The command `python3 -m flow_study.run --mode all --jobs 3` combines the training and evaluation steps. A complete local run needs disk space for the oracle cache. Reduce the worker count if memory is limited. The runner refuses to resume across changes to the source or runtime signature.

## Read the evidence

Each episode is keyed by map, seed, policy and start ID. The 16 columns `z0` through `z15` give first-action return particles after adding back the start potential. For a capture on step $k$ the observed target is $0.99^{k-1}$. A timeout yields zero. Compare the empirical continuous ranked probability score (CRPS) to the absolute error of a point prediction at the same particle mean. Lower scores are better. The empirical score is the mean absolute error across particles minus half the mean distance over all ordered pairs of particles, including each particle paired with itself.

The 10th and 90th percentiles use linear interpolation between sorted particles. Coverage counts outcomes inside those endpoints. The interval from zero to the smallest positive return, excluding both endpoints, contains no valid outcome. Mass there and mass outside [0, 1] are disjoint diagnostics. The score compares each controller with the returns it actually earned. Each state has just one realized outcome per model, so these measurements cannot establish conditional calibration.

## Isolate the velocity field on a known target

The [two-outcome diagnostic](../scripts/flow_toy.py) skips the GNN and replay entirely. A hypothetical action either captures on step 36 or times out. The starting potential is 0.25. For each capture probability, the script fits the 16 velocity coefficients directly by solving the linear least-squares problem for the conditional matching loss. It uses midpoint quadrature with 1,024 Gaussian source quantiles and 64 time points, and includes both endpoints with their exact probabilities.

```bash
python3 scripts/flow_toy.py
```

The [saved values](../results/flow/toy.csv) compare the study's four solver steps to 64 steps using the same fitted coefficients and 16 source particles. Wasserstein-1 is the average absolute gap between the sorted predictions and their exact target quantiles. Each probability is a multiple of 1/16. The final two counts give the numbers of particles within 0.05 of zero and the capture return. This is a test of the chosen grid, matching loss and finite solver, independent of control performance.

## Check a cross-platform replay

After the local simulator build and the forecast download, run `python3 scripts/flow_replay.py`. It reloads both flow policies for seed 0, replays all 200 starts on the first map twice, compares each episode and initial forecast with Colab, and prints a CSV. Other maps and seeds are available through `--map-index` and `--seed`. The [stored replay](../results/flow/mac_replay.csv) records the Mac check. The script keeps new oracle tables in a temporary folder.
