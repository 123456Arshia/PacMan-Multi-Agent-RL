# Build and run the experiments

[Project overview](../README.md) · [Code guide](README.md) · [Results and protocols](../results/README.md)

For the matched-control study, the final one, follow [its own guide](CONTROLS.md). This page covers the C++ programs and the benchmark of version 1.0.0, the [first version](EVIDENCE.md#what-changed-since-version-100) of 19 December 2026.

## Verify the benchmark of version 1.0.0 offline

[See the demo](https://123456arshia.github.io/PacMan-Multi-Agent-RL/) for a worked example. To check the archived benchmark locally, start in the repository root. The offline check needs only the Python standard library.

```bash
python3 -B -E -S scripts/check_study.py
```

Expect **288,000 episodes**, **seven tables** and **34 paired contrasts**. The horizon-aware hybrid captured on 62.92% of starts across seeds, compared with 38.23% for the original hybrid on these same maps. The frozen teacher, which this benchmark left out, reaches [67.1%](EVIDENCE.md#what-changed-since-version-100).

The clone includes layouts, starting positions, checkpoints, episode records and summary tables. The larger raw forecasts are separate [release assets](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/tag/v2.0.0). For all three forecast archives, run `python3 scripts/fetch_forecasts.py` once with internet access. For a single study, add `--study horizon`, `--study hybrid` or `--study flow`. If you have the release files locally, use `python3 scripts/fetch_forecasts.py --from-dir /path/to/assets` instead. The helper verifies the uncompressed files against the committed SHA-256 digests. Follow the [finite-horizon](HORIZON.md), [hybrid](HYBRID.md) or [flow](FLOW.md) guide for the full checks. You can also [build the Python simulator](../python/README.md#reproduce-on-a-fresh-machine) and rerun a model locally.

## Earlier C++ benchmarks

Run these commands from the repository root in a Bash-compatible shell. Sections 2 to 4 share one build, described below the table.

| Goal | Requirements |
| --- | --- |
| Check the reported numbers from CSVs | Python 3.8+ with the standard library |
| Run a scripted match or the exact solver | C++20 compiler, CMake 3.22+ and Ninja |
| Train and evaluate C++ neural policies | The C++ tools above plus a compatible LibTorch installation |
| Rebuild the original statistical reports | Python 3 with NumPy for the scripts that use it |

OpenMP is optional. Without it the C++ programs use one thread and give the same results. Apple's compiler does not find OpenMP by default. The command-line experiments run on CPU without Qt.

Most sections below use the same build. Run these two commands once, from the repository root.

```bash
cmake -S . -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON
cmake --build build/core --parallel 2
```

## 1. Check the imitation results

```bash
python3 scripts/check_imitation.py
```

The script reads [the oracle counts](../results/imit/oracle_stats.csv) to select the 15 qualifying test layouts. It then aggregates [state evaluations](../results/imit/states/) and [episodes](../results/imit/episodes/) for seeds 0 and 1. It checks the optimal-action and minimax capture rates against [summary.csv](../results/imit/summary.csv) without writing any files.

For `shared_ego-dist`, expect **79,440 / 120,000** oracle-optimal joint actions. Capture counts against P1, P3 and P5 should be **11,321**, **3,161** and **1,146**, each out of 15,000 episodes. See the [experiment guide](../results/README.md) for what those measures mean.

## 2. Try the exact solver

```bash
build/core/src/app/pm_oracle --map maps/loops_a.txt --cache build/tour \
  --stats-out build/tour/stats.tsv \
  --starts maps/starts/loops_a_test.txt --starts-out build/tour/games.csv
awk -F, '$7 == 1 {n++} END {print n " of 500 games won"}' build/tour/games.csv
```

The program solves the map in about two seconds and then plays one game against P5 from each of the 500 fixed starts. Expect `500 of 500 games won`. In `games.csv`, `T_start` is the number of moves the solver guarantees and `T_episode` is the move on which the game ended. [How the solver works](CPP.md)

Here the solver knows that the evader is P5. Add `--labels all --opponents P5,P3,P1` to use the table that assumes nothing about the evader. It then plays 500 games against each of three evaders and wins all 1,500, so the last command prints `1500 of 500`. On maps with rooms or open areas, a capture is certain against every evader only from some of the starts.

## 3. Run a scripted baseline

This reproduces a result from the [single-layout experiment](../results/e1/REPORT.md). The scripted G3 team tries to shrink the region that Pac-Man can reach before either ghost. Each pursuer replaces its scripted move with a random one 40% of the time, a value chosen on validation starts.

```bash
build/core/src/app/pm_baselines --map loops_a --opp P5 \
  --starts maps/starts/loops_a_test.txt --policies G3 \
  --eps-grid 0.4 --threads 1 --out build/core/baseline.csv
cat build/core/baseline.csv
```

The CSV should contain **199 captures and 301 timeouts in 500 episodes** (39.8%). To change just the opponent, replace `--opp P5` with `--opp P3` and use `--out build/core/p3.csv`. The same team then captures the distance-based evader in 479 of 500 episodes (95.8%).

## 4. Run the core tests

These two programs print the name and result of each test as it runs. The first takes a few seconds and the second about two minutes on one core.

```bash
build/core/tests/pm_test_sim
build/core/tests/pm_test_exact
```

Expect 43 simulator tests and 27 solver tests without a failure. Three of the 27 are slow and skip themselves. Run those with `ctest --test-dir build/core -L slow --output-on-failure`. To run only some tests, add a part of their names, for example `build/core/tests/pm_test_exact brute_force`.

With GCC you can run everything except the slow tests in one command.

```bash
ctest --test-dir build/core -LE slow --output-on-failure
```

**On a Mac with Apple's compiler, one check in this list fails.** It is `pm_starts_verify`, and the committed files are fine. The [legacy exporter](../src/app/export_stage0_starts.cpp) samples with `std::uniform_int_distribution`. Apple Clang with libc++ can generate different sequences from GCC with libstdc++. Check the saved files independently with `(cd maps/starts && shasum -a 256 -c SHA256SUMS)`. To reproduce the legacy sequences with GCC 15 installed, configure a separate build.

```bash
CC=gcc-15 CXX=g++-15 cmake -S . -B build/gcc -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON
cmake --build build/gcc --parallel 2
OMP_NUM_THREADS=2 ctest --test-dir build/gcc -LE slow --output-on-failure
```

## 5. Train and evaluate a small neural policy

Set `LIBTORCH` to the installation prefix containing `share/cmake/Torch/TorchConfig.cmake`. Use a fresh build directory so the core build's disabled Torch setting does not carry over. If you use Homebrew on Apple Silicon, the prefix may be `/opt/homebrew/opt/pytorch`.

```bash
export LIBTORCH="/path/to/libtorch"
cmake -S . -B build/rl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build build/rl --parallel 2 --target pm_train pm_eval
```

Check the configure output for `LibTorch found`. CMake can complete successfully while skipping neural targets if it cannot find Torch. If the machine runs out of memory while compiling, use `--parallel 1`.

```bash
build/rl/src/app/pm_train --config configs/e1_template.cfg \
  --set steps=6000 --out-dir runs/quickstart

build/rl/src/app/pm_eval --policy snapshot:runs/quickstart/snap_6000.pt \
  --map loops_a --opp P5 --starts maps/starts/loops_a_val.txt \
  --limit 20 --out runs/quickstart/validation.csv
```

The [configuration](../configs/e1_template.cfg) uses a value decomposition network (VDN). After 5,000 warm-up steps, the last 1,000 steps give 250 updates. Expect `snap_6000.pt` and a validation CSV with 20 episodes. This short run checks the training and evaluation pipeline. Its capture rate says little about performance after a full training run.

Use a new output directory for each run and point `pm_eval` to the matching snapshot. For the single-layout study, consult the [training schedule](../configs/e1_jobs.txt) and [selection rules](EXPERIMENT_PLAN.md) before comparing scores.

## Working with the experiment archive

Keep new runs under `runs/` or `scratch/`. Some original scripts write into `results/` or regenerate map files by default. Review their arguments before rerunning a full study. The [experiment index](../results/README.md) connects each report to its inputs, protocols and analysis scripts.
