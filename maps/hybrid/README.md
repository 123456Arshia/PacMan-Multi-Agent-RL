# Fresh test maps for the hybrid experiment

This evaluation uses 12 new maps drawn from the same six strata as [phase 2](../phase2/README.md). Within each map, all methods and training seeds face the same 200 starts against P5. The new maps stay outside training, validation and model selection.

The solver retained 12 of 13 candidates. Seed 5001 had a maximum W of 94 steps, above the cutoff of 90. The accepted graphs have 153–242 nodes. The simultaneous-game solver guaranteed capture within 84 steps across all 70,770,498 valid ordered starts, and the oracle caught the evader within its guarantee on all 2,400 sampled starts.

## Frozen design

Use the existing [map generator](../../scripts/gen_maps.py) in increasing seed order. Take the first two eligible maps in each stratum. No learned or scripted team scores enter these choices.

| Layout family | Bordered | Wrapping |
| --- | --- | --- |
| Maze | 5001–5099 | 5101–5199 |
| Rooms | 5201–5299 | 5301–5399 |
| Open arena | 5401–5499 | 5501–5599 |

The [hybrid driver](../../scripts/hybrid_maps.py) uses the original [phase 2 filters and simulator checks](../../scripts/phase2_maps.py). For order-b W, at least 99.9% of valid ordered starts must be forced and the maximum finite capture time must be at most 90 steps. In simultaneous play against P5, at least 99% of valid ordered starts must guarantee capture within 90 steps and all must guarantee capture within 100. The solver checks exact integer counts over the full set of valid starts.

Protocol R requires both pursuers to start at least eight shortest-path steps from the evader. We retain the existing `startset-phase2-test-<map>` stream convention with seed zero and indices 0–199. The new map names give every stream a distinct key. Each stream generates 200 starts, verified for uniqueness up to exchange of pursuer identities. The verifier checks graph novelty against all 180 earlier layouts and within this split using the sorted neighbor-degree signatures from phase 2.

### Start stream check

The preliminary stream for `maze_b_s5003` repeated a position under the pursuer-exchange check. Before any learned policy evaluation, we prefixed every map name with `hybrid_` to create a separate deterministic stream namespace. This preserves the generator seeds, geometry, eligibility filters and number of starts. All layouts use the same naming rule. The final stream for that map is `startset-phase2-test-hybrid_maze_b_s5003`.

## Files and verification

- [Test list](test_set.txt) identifies the layout, frozen starts and opponent for each test.
- [Candidate log](CANDIDATES.csv) records all decisions in seed order within each stratum. [Accepted layouts](STATS.csv) contains the exact eligibility counts for the final set.
- [Oracle references](oracle/) record the guaranteed capture time `T_start` and a reference rollout time `T_episode` for each sampled start. These files are for post-episode diagnostics.
- [SHA-256 manifest](SHA256SUMS) covers the new maps, starts, references, corresponding P5 files in `configs/`, statistics and test list. Paths are relative to the repository root.

The fast check uses only the Python standard library. Run from the repository root.

```bash
python3 scripts/hybrid_maps.py --check
```

To independently regenerate the data with the [existing build environment](../../python/README.md), run the following. The build uses temporary space for exact tables and requires any previously frozen file to match byte for byte.

```bash
cmake --build build/imit --target pm_ptable pm_oracle pm_starts --parallel 2
python3 scripts/hybrid_maps.py --build --jobs 3
```
