# Horizon study test split

The test set comprises 12 new layouts from the same three generators as the training maps, with 200 common P5 starts per layout. Every controller and training seed faces the same 2,400 test cases. Training and validation layouts remain unchanged. The comparison measures transfer to new instances of the same three procedural families.

Twelve of the 14 candidates qualified. The order-b maximum capture times of 106 and 91 for seeds 6001 and 6002 exceeded the cutoff. The accepted graphs have 149–237 playable nodes. The simultaneous P5 solver guaranteed capture within 81 moves from all 72,126,396 valid ordered starting tuples. The oracle captured within its guarantee on all 2,400 sampled starts.

## Selection and pairing

Take the first two eligible layouts in each stratum, in order of increasing geometry seed. The [horizon driver](../../scripts/horizon_maps.py) uses the original [phase 2 solver and filters](../../scripts/phase2_maps.py). No learned or scripted pursuit scores influence eligibility.

| Family | Bordered | Wrapping |
| --- | --- | --- |
| Maze | 6001–6099 | 6101–6199 |
| Rooms | 6201–6299 | 6301–6399 |
| Open arena | 6401–6499 | 6501–6599 |

Evaluate exact integer counts over all valid ordered Protocol R starting tuples. The order-b solver W must force capture from at least 99.9% of starts with maximum finite time at most 90. The simultaneous P5 solver must guarantee capture within 90 moves from at least 99% of starts and within 100 moves from all starts.

Every layout name begins with `horizon_`. The simulator samples the stream `startset-phase2-test-<map>` at seed zero, giving each layout a distinct stream key. Start IDs 0–199 determine the tie-breaking stream. Protocol R places both pursuers at least eight shortest-path moves from the evader. We check all positions, including possible duplicates after exchanging pursuer identities.

### Start stream audit

The preliminary stream for `horizon_open_b_s6402` had 198 distinct positions. Rows 174 and 184 duplicated rows 166 and 1 respectively. We used a second deterministic stream for that layout, `startset-phase2-test-horizon_open_b_s6402_draw2`, before policy evaluation. This changes the stream name and preserves the exact map bytes and geometry seed. Both map files have the same SHA-256 digest, `432317e83f4453aab22bfda079a3d788db9b71be9c7e5dcaedb12ea90bb5243b`.

The verifier compares sorted neighbor-degree signatures of the playable graphs. The new signatures must differ from one another and from all 192 earlier layouts, including the [phase 2](../phase2/README.md) and [hybrid](../hybrid/README.md) splits. It reconstructs the wrap edges and shortest paths, checks the valid tuple counts and verifies each oracle capture against its guarantee.

## Reproduction

Run from the repository root. The fast verifier uses only the Python standard library.

```bash
python3 scripts/horizon_maps.py --check
```

To regenerate the data after the [Python setup](../../python/README.md), build the simulator tools and run the generator. The driver uses temporary solver caches and verifies that any existing artifacts match byte for byte.

```bash
cmake --build build/imit --target pm_ptable pm_oracle pm_starts --parallel 2
python3 scripts/horizon_maps.py --build --jobs 3
```

- The [test list](test_set.txt) pairs each map with its frozen starts and P5.
- [Candidate decisions](CANDIDATES.csv) include rejected seeds. [Accepted layouts](STATS.csv) lists the final map statistics and solver counts.
- [Oracle rollouts](oracle/) give the simultaneous guarantee `T_start` and observed oracle time `T_episode` per start. These serve as reference data for post-episode checks.
- The [SHA-256 manifest](SHA256SUMS) covers the new grids, starts, simulator reference files in `configs/`, oracle rollouts, test list and statistics tables.
