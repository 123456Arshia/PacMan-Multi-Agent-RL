# Finite-horizon study data dictionary

This page covers the benchmark in `results/horizon`. For the files in `results/controls`, see the [matched-control guide](CONTROLS.md#files-in-resultscontrols).

[Study protocol](../results/horizon/PROTOCOL.md) · [Map selection](../maps/horizon/README.md) · [Results](../results/horizon/REPORT.md) · [Training and replay](HORIZON.md)

Paths below refer to [`results/horizon/`](../results/horizon/) unless stated otherwise. Run commands from the repository root. The [offline check](../scripts/check_study.py) rebuilds seven capture tables and 34 paired comparisons using only Python's standard library.

```bash
python3 -B -E -S scripts/check_study.py
```

## Cases, runs and joins

The unit of evaluation is one pursuit from a fixed start against the scripted evader P5. Each of **12 policies × 10 training seeds** plays the same **12 maps × 200 starts**. The 288,000 learned episodes reuse 2,400 distinct cases. Each policy has 24,000 episodes. The scripted G4 baseline plays each case once.

| Key | Use |
|---|---|
| `map` | Filename stem in [the ordered test list](../maps/horizon/test_set.txt). Join to [STATS.csv](../maps/horizon/STATS.csv) on this field alone. Its `seed` is the layout generator seed. |
| `map, start_id` | A case. IDs 0–199 restart on each map. Join to `maps/horizon/oracle/<map>.csv` on both fields. The first column of `maps/horizon/starts/<map>_test.txt` is the ID, followed by zero-based row and column pairs for the evader, pursuer 0 and pursuer 1. Skip lines beginning with `#`. |
| `policy, seed` | A fitted model. Training seeds are 0–9. Every policy with the same seed uses that seed's imitation teacher. |
| `map, seed, policy, start_id` | Unique [episode](../results/horizon/test_episodes.csv). To compare two learned policies, filter each separately and join one-to-one on `map, seed, start_id`. |

Each of `maze`, `rooms` and `open` contributes two bordered and two wrapping maps. [CANDIDATES.csv](../maps/horizon/CANDIDATES.csv) includes rejected candidates. Use the 12 retained maps in `STATS.csv`. The suffix `_draw2` on one open map identifies its replacement start stream. Preserve the full stem in joins.

## Episode log

All three actors move simultaneously. The [evaluator](../python/pursuit/evaluate.py) checks actions against the [exact solver](../src/exact/sim_table.hpp) after play.

| Field | Meaning and checks |
|---|---|
| `captured`, `steps` | 1 for a same-cell or cell-swap capture, 0 for timeout. Steps count joint moves including the terminal move, from 1 to 100. A timeout always has 100 steps. A capture on move 100 is a win. |
| `initial_T` | Minimum worst-case moves to capture under simultaneous play against P5's possible moves. Equals the oracle row's `T_start`. The oracle's realized duration `T_episode` may be shorter. The separate `W` column assumes the evader moves first and reveals its move. |
| `optimal` | Count of decisions in the oracle's optimal joint-action set on the states this policy visited, including any tied optimum. Range 0 to `steps`. |
| `first_error` | One-based index of the first decision outside that set. Blank exactly when `optimal == steps`. Otherwise between 1 and `optimal + 1`. An error can precede a successful capture. |
| `revisits`, `switches` | Decisions at previously seen ordered triples of positions within this episode, and decisions changed from greedy by a repeat penalty. The position key omits time. All switches are zero in this study. |

[`test_g4.csv`](../results/horizon/test_g4.csv) stores one row per map with total captures, episodes and steps. It supports comparisons of rates at map level. Individual G4 outcomes are unavailable for pairing with learned episodes.

### Matched outcomes by opening decision

The [opening analysis](../results/horizon/opening_outcomes.csv) was added after the original report. It describes which matched starts contribute to the overall gap. Rebuild it from the episode log with `python3 -B -E -S scripts/opening_outcomes.py` or append `--check` to verify the supplied file.

For each reference, pair the horizon-aware hybrid (`horizon_il`) with that controller on map, start ID and seed. A blank `first_error` or a value greater than 1 denotes an oracle-optimal opening. The `optimal_opening` field records which policies opened optimally (`both`, `primary_only`, `reference_only` or `neither`). Two optimal openings can be different moves.

Every pair contributes to one of four outcome counts. Either both policies captured, both timed out, only the horizon-aware policy captured (`gained`), or only the reference captured (`lost`). For each opening group, `net_captures` equals gained minus lost. The group's `contribution_pp` divides that net by **all 24,000 pairs** for the comparison and multiplies by 100. Summing the four contributions recovers the full difference up to rounding. For a capture rate *within* a group, use `pairs` in that row as the denominator. The group depends on the policies' choices and cannot isolate the causal effect of the first move.

## Reading a first-action forecast

The [runner](../python/horizon_study/run.py) stores **one forecast for the first selected move** per learned episode. Fetch the compressed [release file](https://github.com/123456Arshia/PacMan-Multi-Agent-RL/releases/download/v2.0.0/horizon-forecasts.f32.gz) with the helper, which verifies the decompressed size and SHA-256.

```bash
python3 scripts/fetch_forecasts.py --study horizon
```

`forecasts.f32` has no header, keys or padding. Its little-endian float32 records follow the original episode CSV in test-list order, then ascending seed, then [policy order](../python/horizon_study/learner.py), then ascending start ID. Sorting the CSV before decoding breaks this correspondence.

| Policies in storage order | Record |
|---|---|
| `base`, `clock`, `nstep`, `imitate`, `priority`, `calibrate`, `mask`, `clock_il`, `horizon_il`, `full` | 101 floats (404 bytes). Index 0 is timeout mass. Index k, from 1 through 100, is the **joint** probability of capture on step k. Each probability is in [0, 1]. The scorer accepts a sum within 0.00001 of one and renormalizes. |
| `qr`, `flow` | 16 floats (64 bytes). Equally weighted return estimates from quantile regression or flow matching. The writer already added the initial shaping potential back. Score the values without clipping. |

The file has exactly 100,032,000 bytes, or 24,000 × (10 × 404 + 2 × 64). Change the four arguments below to select any episode. The CSV scan tracks byte offsets without loading the forecast file into memory.

```python
import csv
import math
import struct
from pathlib import Path

root = Path("results/horizon")

def forecast(map_name, seed, policy, start_id):
    wanted = (map_name, seed, policy, start_id)
    offset = 0
    with (root / "test_episodes.csv").open(newline="", encoding="utf-8") as rows:
        for row in csv.DictReader(rows):
            key = (row["map"], int(row["seed"]), row["policy"], int(row["start_id"]))
            fmt = "<16f" if row["policy"] in ("qr", "flow") else "<101f"
            size = struct.calcsize(fmt)
            if key == wanted:
                with (root / "forecasts.f32").open("rb") as data:
                    data.seek(offset)
                    return row, struct.unpack(fmt, data.read(size))
            offset += size
    raise KeyError(wanted)

row, z = forecast("horizon_maze_b_s6003", 0, "horizon_il", 0)
if len(z) == 101:
    mean = math.fsum(p * 0.99**i for i, p in enumerate(z[1:])) / math.fsum(z)
else:
    mean = math.fsum(z) / 16
observed = int(row["captured"]) * 0.99**(int(row["steps"]) - 1)
print(len(z), round(mean, 6), round(observed, 6))
```

Expected output is `101 0.554064 0.668972`. A capture on step k returns 0.99 raised to k − 1. A timeout returns zero.

## Aggregation and units

- **Capture.** [`summary.csv`](../results/horizon/summary.csv), `by_family.csv`, `by_map.csv`, `by_seed.csv` and `by_map_seed.csv` group by policy and the named dimensions. `capture_pct` is 100 × captures / episodes. `gap_pp` subtracts the corresponding `g4_pct`. `seed_sd_pp` is the sample standard deviation of ten seed rates in percentage points. G4 has no training seed. `mean_steps` includes timeouts.
- **Decisions.** `in_play_pct` and `revisit_pct` divide summed optimal or repeated decisions by total moves. Longer episodes contribute more. The [diagnostics](../results/horizon/diagnostics.csv) and `diagnostics_by_seed.csv` instead count episodes. `optimal_through_k_pct` counts no deviation through move k or earlier capture. `episodes_revisiting_pct` counts any revisit. `win_pct_given_error` conditions on episodes with a deviation. `win_steps_mean` includes captures only.
- **Pairing.** [`paired.csv`](../results/horizon/paired.csv) and `paired_by_seed.csv` give policy minus reference. `gained` counts wins unique to the policy, `lost` wins unique to the reference. `delta_pp` is 100 × (gained − lost) / matched cases. Seed and map win counts compare totals within each group. The two-sided 95% intervals use the mean paired seed difference ± 2.26216 × its sample SD / √10. They condition on these maps and starts, without multiplicity adjustment. [`posthoc.csv`](../results/horizon/posthoc.csv) separates three later comparisons.
- **Forecasts.** [`forecasts_summary.csv`](../results/horizon/forecasts_summary.csv) and `forecasts_by_seed.csv` average per-episode [scores](../scripts/horizon_report.py). `point_mae` uses absolute error of the forecast mean. `crps` integrates the squared difference between predicted and observed return CDFs. Lower is better for both. `outside_unit_fraction` measures mass outside [0, 1] and `positive_gap_fraction` mass strictly between 0 and 0.99⁹⁹. Capture fields use fractions from 0 to 1. Only hybrids provide `predicted_capture` and `brier`, the mean squared error of that probability against the capture flag. Every policy generates its own observed outcomes.

## Training and audit records

Each `models/<policy>_s<seed>.pt` has a matching `train/<policy>_s<seed>.csv` with 48 rows. The key is `policy, seed, batch`. Batches 0–47 cover two shuffled passes through 24 training maps. Each logs `map`, exploration probability `epsilon`, `blocks` of 32 sampled starts, exploratory `captures`, 2,560 `transitions`, 40 optimizer `updates`, their mean `loss`, `device` and cumulative peak allocated bytes for this run (`peak_cuda_bytes`). The transition budget may cut short a block. Loss scales differ by objective. Training start streams under `starts/` are separate from the test cases.

[`run.json`](../results/horizon/run.json) identifies the runtime, policy order and source hashes. [`frozen.json`](../results/horizon/frozen.json) binds the weights, logs and training inputs before testing. `eval/<map>.json` supplies checksums for each map's episode and forecast records. After fetching the forecasts, verify the [manifest](../results/horizon/SHA256SUMS) and derived tables with the following commands.

```bash
python3 -B -E -S scripts/horizon_maps.py --check
python3 -B -E -S scripts/horizon_check.py --dir results/horizon
python3 -B -E -S scripts/horizon_report.py --dir results/horizon --check
python3 -B -E -S scripts/horizon_diagnostics.py --dir results/horizon --check
```
