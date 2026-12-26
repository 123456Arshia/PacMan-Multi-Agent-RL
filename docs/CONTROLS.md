# Reproducing the matched-controls study

[Results](../results/controls/ANALYSIS.md) · [Protocol](../results/controls/PROTOCOL.md) · [Deviations](../results/controls/DEVIATIONS.md) · [Definitions](DEFINITIONS.md) · [New maps](../maps/controls/README.md)

The study trains 14 configurations with ten seeds each, plays them on 36 new maps and on the benchmark's 12 maps, and replays the archived benchmark models against six evaders.

## Rebuild every table from the archived episodes

These checks need no GPU. The first three use only the Python standard library. The last two need NumPy.

```bash
python3 -B scripts/controls_maps.py --check
```

```bash
python3 -B scripts/controls_guarantees.py --check
```

```bash
python3 -B scripts/paper_tables.py --check
```

```bash
python3 -B scripts/controls_report.py --check
```

```bash
python3 -B -m unittest discover -v -s tests -p test_controls_report.py
```

## Train and evaluate on a GPU

The [notebook](../notebooks/Pursuit-Controls.ipynb) contains the source, maps, teachers and tests. It checks the GPU, builds the C++ simulator, runs the tests, trains all 140 models, freezes them, plays the test maps and packs the results. The archived run used a Colab T4 and took 53 minutes from the build to the last game. Set `SAVE_TO_DRIVE` in the first cell to continue after a lost session.

To run the same steps on your own machine, build the extensions as in the [Python setup](../python/README.md#reproduce-on-a-fresh-machine), then

```bash
python3 python/build_arena.py
```

```bash
FLEET_DEVICE=cuda python3 -m unittest -v python/test_fleet.py
```

```bash
python3 -m controls_study.fleet --mode train --device cuda
```

```bash
python3 -m controls_study.fleet --mode evaluate --suite controls --device cuda
```

Two more suites need the archived benchmark models and run on a CPU. The first replays the benchmark against every evader. The second collects the forecasts used for recalibration.

```bash
python3 -m controls_study.evaluate --suite published --jobs 4
```

```bash
python3 -m controls_study.evaluate --suite validation --jobs 6
```

Then archive the run and rebuild the tables and figures.

```bash
python3 -m controls_study.archive
```

```bash
python3 scripts/controls_report.py && python3 scripts/paper_tables.py && python3 scripts/controls_figure.py
```

A rerun will not match bit for bit. Mirror-image moves have equal value, so the last bit of a score decides between them, and one different move changes the rest of the run.

## Code

| Part | File |
|---|---|
| Configurations, targets and losses | [learner.py](../python/controls_study/learner.py) |
| Reference CPU trainer and evaluator | [run.py](../python/controls_study/run.py) · [evaluate.py](../python/controls_study/evaluate.py) |
| GPU trainer that stacks all runs of one critic | [fleet.py](../python/controls_study/fleet.py) |
| Multithreaded C++ simulator and the 43 features | [fleet.hpp](../python/controls_study/fleet.hpp) · [features.hpp](../python/controls_study/features.hpp) |
| Agreement between the two implementations | [test_fleet.py](../python/test_fleet.py) · [test_controls.py](../python/test_controls.py) |
| Intervals, recalibration and all tables | [controls_report.py](../scripts/controls_report.py) |

## Files in `results/controls`

| File | Contents |
|---|---|
| `episodes.npz` | Length, outcome and first-move forecast of all 5,232,000 episodes, with an index of blocks |
| `models/seed*.pt` | Weights of the 14 configurations at both budgets, one file per seed |
| `train.csv`, `curves.csv` | Training log per batch, and validation captures every 16 batches |
| `capture.csv`, `by_family.csv` | Capture against P5 by split, configuration and budget |
| `contrasts.csv`, `family_contrasts.csv` | Paired differences with both intervals. `source` is `matched` for new models, `archived` for benchmark models and `teacher` for policies without learning |
| `evaders.csv` | Capture against each evader |
| `calibration.csv`, `reliability.csv` | Forecast scores before and after recalibration |
| `validation_curves.csv`, `convergence.csv` | Learning curves and paired changes within training windows |
| `published_intervals.csv`, `parity.csv` | Benchmark contrasts with maps resampled, and replay and retraining checks |
| `guarantees.csv` | Starts with a guaranteed capture, against P5 and against any evader |
| `run.json`, `frozen.json`, `SHA256SUMS` | Hardware, source hashes, digests of the frozen models and of the archive |

In `contrasts.csv`, `low_pp` and `high_pp` come from the bootstrap over seeds and maps. `seeds_low_pp` and `seeds_high_pp` hold the maps fixed.
