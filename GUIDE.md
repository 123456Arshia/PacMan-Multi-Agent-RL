# Run the pursuit study

[Paper](paper.pdf) · [Results](results/README.md) · [Python models](code/python/README.md) · [Automated checks](.github/workflows/verify.yml)

## Start here

Use Python 3.11 and a macOS or Linux shell. From the repository root, run these commands once. **Stay in `code/` for every other command in this guide.** In the original experiment files, “repository root” refers to this directory.

```bash
cd code
python3.11 prepare.py
python3.11 -B scripts/build_demo.py
```

Open `code/build/demo/index.html` in a browser. Choose any of the 36 unseen maps to replay the frozen teacher and five-step hybrid from one shared opening. The results table uses all 100 openings per map and seed. Switch to **12-map benchmark** (`benchmark.html`) to replay four policies from the earlier study. Both demos work offline without installing packages, compiling code or training a model.

The [demo builder](code/scripts/build_demo.py) checks all 72 reconstructed paths against the maps, starting positions, capture outcomes and durations. Run `python3.11 -B scripts/build_demo.py --check` to verify both demos without writing HTML.

[prepare.py](code/prepare.py) verifies [evidence.zip](results/evidence.zip) and restores 986 files under `maps/`, `configs/` and `results/`. These local folders are ignored by Git. The script fills in missing files and stops if it finds edits. Run `python3.11 prepare.py --check` to check an existing copy without writing. The study protocol and deviations are in `results/controls/PROTOCOL.md` and `results/controls/DEVIATIONS.md`.

## Verify the saved results

For a quick check with the Python standard library, run `python3.11 -B scripts/verify_all.py --stdlib`. To recompute the statistics, install NumPy and SciPy in an isolated environment.

```bash
python3.11 -m venv build/check
source build/check/bin/activate
python -m pip install -r requirements.txt
python -B scripts/verify_all.py
```

The last line should read `All 15 requested checks passed.`. The verifier checks 361 source entries against the experiment manifests, reports three documented revisions and recomputes the comparisons offline. It leaves the saved games and weights unchanged. Run `python -B -m unittest discover -s tests -p 'test_*.py'` to test the validators themselves.

To trace a particular claim, run `python -B scripts/NAME.py --check` with one of these scripts.

| Question | Script | Evidence |
|---|---|---|
| How often did each policy catch the evader? | [controls_report.py](code/scripts/controls_report.py) | [Rates](results/capture.csv) and [paired differences](results/contrasts.csv) |
| When did the five-step hybrid catch up? | [capture_timing.py](code/scripts/capture_timing.py) | [Capture counts at four turns](results/capture_timing.csv) |
| How did results vary across training and unseen maps? | [known_vs_new.py](code/scripts/known_vs_new.py) | [Map comparison](results/known_vs_new.csv) |
| How much did selection among 14 configurations matter? | [paper_selection.py](code/scripts/paper_selection.py) | Long-budget comparisons against the same teacher |
| How sensitive were results to maps, seeds and the repeat rule? | [controls_review.py](code/scripts/controls_review.py) | Replay files under `results/controls/review/` |

The main comparison pairs 36 maps × 10 training seeds × 100 starts. At turn 100 the hybrid alone won 5,754 pairs and the teacher alone won 4,679. The difference is 1,075 additional captures out of 36,000. The uncertainty calculation resamples maps and seeds because individual games share both.

## Inspect a decision

With the environment above active, open the [teacher notebook](code/demo/teacher_decisions.ipynb).

```bash
python -m pip install -r demo/requirements.txt
python -m jupyterlab demo/teacher_decisions.ipynb
```

Run the cells in order. Change `turn` to see how the seed-0 teacher scores legal move pairs on a CPU. I chose this example because the teacher runs out of time where the solver succeeds.

To regenerate the [side-by-side replay](code/demo/pursuit.gif) from the [recorded moves](code/demo/pursuit.json), run `python -m pip install Pillow matplotlib` and `python -B scripts/pursuit_figure.py`. The output goes to `build/demo/pursuit.gif`.

## Build and test the exact solver

Install CMake 3.22 or later, Ninja and a C++20 compiler. These commands build the simulator and solver, run the core tests and solve 500 fixed starts on one map.

```bash
cmake -S . -B build/imit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
cmake --build build/imit --target pm_oracle pm_starts pm_test_sim pm_test_exact --parallel 2
build/imit/tests/pm_test_sim
build/imit/tests/pm_test_exact
build/imit/src/app/pm_oracle --map maps/loops_a.txt --cache build/tour \
  --stats-out build/tour/stats.tsv --starts maps/starts/loops_a_test.txt \
  --starts-out build/tour/games.csv
awk -F, '$7 == 1 {n++} END {print n " of 500 games won"}' build/tour/games.csv
```

Expect 500 wins. To recompute the four opening costs for the paper's maze example, link [opening.cpp](code/scripts/opening.cpp) against the same libraries.

```bash
c++ -O2 -std=c++20 -Isrc scripts/opening.cpp \
  build/imit/src/exact/libpm_exact.a build/imit/src/sim/libpm_sim.a \
  -o build/opening
build/opening
```

## Check the frozen models

After building the solver, use the same Python environment to compile the [Python extensions](code/python/README.md#reproduce-on-a-fresh-machine). Repeat the exports whenever you start a new shell in `code/`.

```bash
python -m pip install -r python/requirements.txt
python python/build_engine.py
python python/build_arena.py
export PYTHONPATH=build/python:python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B scripts/verify_all.py --models
python -B scripts/pursuit_replay.py --check
python -B scripts/inspect_game.py
```

The verifier now runs **17 checks**, including opening forecasts and sensitivity to the remaining clock. The forecast check reconstructs actions from weights because the GPU archive omitted action IDs. Near ties can produce different choices across processors. The final two commands replay the maze and compare the solver, teacher and hybrid move by move.

To check the 36-map demo against the frozen models, run `python -B scripts/study_replays.py --check` in the same environment. The [replay script](code/scripts/study_replays.py) reconstructs both paths on CPU and checks the moves in the C++ simulator. I fixed training seed 0 and chose the first opening on each map where both outcomes and durations matched the archive. That was start 0 on 34 maps. Earlier starts differed in duration on Rooms 7902 (start 1 used) and Rooms 8402 (start 2 used). The archive does not establish the exact sequence of moves. The results table includes every opening, even when a replay differs.

## Verify the earlier benchmark

The default checks cover the [benchmark](results/benchmark.csv) and 288,000 recorded learned-policy outcomes. To recompute forecast scores, download the separate [v3.0.2 release](https://github.com/123456Arshia/catching-pacman-unseen-maps/releases/tag/v3.0.2) stream and verify its checksum. The uncompressed file takes about 100 MB.

```bash
python -B scripts/fetch_forecasts.py --study horizon
python -B scripts/verify_all.py --forecasts
python -B -E -S scripts/horizon_check.py --dir results/horizon
```

The [archive audit](code/scripts/horizon_check.py) checks 120 checkpoints and reconstructs the training starts and all 24 per-map file digests from the recorded inputs. It runs locally without Git history or a GPU. Omit `--study horizon` from the download command to restore the flow and hybrid forecasts as well.

## Regenerate plots

These commands write figures to `build/paper/figures/`.

```bash
python -m pip install matplotlib==3.7.1 seaborn==0.13.2 pandas==2.0.3
python -B scripts/controls_figure.py
python -B scripts/paper_figures.py
python -B scripts/map_figure.py
```

## Run a new study

For a fresh matched study, use a CUDA-enabled PyTorch installation and compile the extensions with that interpreter. Keep the exports above. Test the setup with `python -m controls_study.fleet --mode smoke --device cuda`. This writes to `runs/controls_smoke/`.

Start with an empty `runs/controls/` for a new experiment. Train 14 configurations with ten seeds each, evaluate all three suites, then pack the 198 evaluation blocks and verify the new tables.

```bash
python -m controls_study.fleet --mode train --device cuda
python -m controls_study.fleet --mode evaluate --suite controls --device cuda
python -m controls_study.evaluate --suite published --jobs 4
python -m controls_study.evaluate --suite validation --jobs 6
python -m controls_study.archive
python -B scripts/controls_report.py --dir runs/controls/archive
python -B scripts/controls_report.py --dir runs/controls/archive --check
```

Preserve the raw shards, models, logs and manifests together. The packer refuses to overwrite an existing archive. The matched runner uses the frozen teachers in `results/phase2/`. To train the earlier imitation and reinforcement learning baselines independently, run `python -m pursuit.phase2 --mode all --jobs 2`. Its outputs stay in `runs/phase2/`.
