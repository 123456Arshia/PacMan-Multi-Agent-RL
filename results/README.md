# Results

[Paper](../paper.pdf) · [Reproduce the tables](../GUIDE.md#verify-the-saved-results) · [Download the evidence](evidence.zip)

## Does fine-tuning improve imitation?

I compared the policies on the same 36 unseen maps, using ten training seeds and 100 starts per map. Each policy has 100 moves to catch the scripted P5 evader. Rows below show the frozen teacher and the three five-step critics without a teacher penalty at the longer training budget. Differences are percentage points relative to the greedy teacher.

| Policy | Training maps | Unseen maps | Gain on unseen maps | Nominal 95% interval |
|---|---:|---:|---:|---:|
| Imitation teacher | 55.85% | 58.20% | — | — |
| Hybrid | 62.41% | 61.19% | +2.99 | [−1.76, +7.84] |
| QR-DQN | 61.81% | 59.95% | +1.75 | [−3.37, +6.87] |
| Grid flow | 59.55% | 58.63% | +0.43 | [−4.26, +5.28] |

The hybrid led on 21 of 36 maps. It won 5,754 games the teacher lost and lost 4,679 games the teacher won. Its net gain of 1,075 came from mazes, where it gained 1,637 wins. It lost ground in rooms and open arenas.

The 36,000 pairs share maps and training seeds. To estimate uncertainty, I resampled maps and seeds independently in 20,000 bootstrap draws and kept the policies paired. I identified the leading configuration after comparing 14 variants. Its approximate simultaneous 95% interval widens to **−3.5 to +9.5 points**. The training-map replay and layout comparisons are exploratory.

## How reliable were the return forecasts?

I checked whether the discounted return from each game fell between the critic’s predicted 10th and 90th percentiles on the first move. The target coverage was 80%. A faster capture earns a higher return, and a timeout earns zero.

| QR-DQN target | Capture rate | Mean interval width | Returns inside the interval |
|---|---:|---:|---:|
| One step | 54.07% | 0.030 | **2.4%** |
| Five steps | 59.95% | 0.201 | **6.7%** |

Both variants used 192 training batches and no teacher penalty. I scored each policy against its own 36,000 games on the unseen maps against P5. The archive stores outcomes without action IDs, so I reconstructed the forecasts on CPU. Excluding 4,179 near ties left one-step coverage at 2.36% to two decimal places. See [Table 5 in the paper](../paper.pdf#page=14) and the [forecast check](../code/scripts/paper_forecasts.py).

## When did the hybrid catch up?

| By move | Teacher captures | Hybrid captures | Difference | Pointwise 95% interval |
|---:|---:|---:|---:|---:|
| 25 | 2,171 | 2,053 | −0.33 | [−0.71, +0.04] |
| 50 | 12,502 | 11,933 | −1.58 | [−4.20, +0.98] |
| 75 | 18,114 | 18,324 | +0.58 | [−2.92, +3.99] |
| 100 | 20,952 | 22,027 | +2.99 | [−1.76, +7.84] |

The hybrid trailed by 569 captures at move 50. It added 10,094 captures in the second half, compared with 8,450 for the teacher. Every interval includes zero. I counted captures at four points in the original games. Since the policies always had 100 moves, I cannot infer how they would play under a shorter deadline.

## Data files

| File | What it contains |
|---|---|
| [Capture rates](capture.csv) | All controllers, budgets and evaluation splits |
| [Paired comparisons](contrasts.csv) | Differences, uncertainty and counts of maps and seeds ahead |
| [Layout comparisons](family_contrasts.csv) | Mazes, rooms and open arenas separately |
| [Timing](capture_timing.csv) | Cumulative and one-sided win counts for the four cutoffs |
| [Training vs. unseen maps](known_vs_new.csv) | Replay on 24 training maps and evaluation on 36 new maps |
| [Alternative evaders](evaders.csv) | Sensitivity to opponent behavior |
| [Calibration](calibration.csv) | Forecast errors before and after recalibration |
| [Earlier benchmark](benchmark.csv) | Separate study on 12 test maps with its own [replay](https://123456arshia.github.io/catching-pacman-unseen-maps/benchmark.html) |

For the main contrast, select `new36`, `P5`, `frozen_teacher`, budget `192` and `hybrid_n5` in the paired comparisons. The budget counts training batches. `greedy` is the frozen imitation teacher.

## Research archive

[Evidence ZIP](evidence.zip) contains 470 map and evaluation files, 125 configurations and 391 result files. [prepare.py](../code/prepare.py) verifies the archive and seven directly copied CSVs. The [timing script](../code/scripts/capture_timing.py) computes the eighth from the saved games.

After setup, the original paths are under `code/`. Start with `results/controls/PROTOCOL.md` and `DEVIATIONS.md` for the design, `run.json` for settings and `episodes.npz` for the paired games. `results/controls/review/` holds the retrospective checks, including the training-map replay. `results/phase2/models/` holds the teachers. The [v3.0.2 release](https://github.com/123456Arshia/catching-pacman-unseen-maps/releases/tag/v3.0.2) includes all three raw forecast downloads with SHA-256 checksums.

The archive includes six pilot records cited in Appendix D, alongside the original protocols, logs and tables. These historical files retain their original paths and references to earlier versions. Use the [current guide](../GUIDE.md) for commands and downloads. The paper links directly to [the matched study settings](https://123456arshia.github.io/catching-pacman-unseen-maps/records/results/controls/run.json) and [paired episodes](https://123456arshia.github.io/catching-pacman-unseen-maps/records/results/controls/episodes.npz) from the same archive.
