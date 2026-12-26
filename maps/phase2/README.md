# Fresh P5 test split

The split holds out **12 new layouts** for final evaluation, with 200 fixed Protocol R starts per layout. Two maps come from each combination of maze, rooms or open arena and bordered or wrapping edges. The training and validation sets stay unchanged. This measures transfer to new layouts from the same generator families.

All 12 first-choice layouts qualified. Their playable graphs have 175–250 nodes. Across 73,723,344 legal ordered starting tuples, the largest simultaneous-game guarantee against P5 is 78 moves. The oracle caught the evader within its guarantee on all 2,400 sampled starts. Within each layout the 200 samples are distinct even after swapping pursuer identities. The new graphs differ from one another and from all 168 original layouts.

## Selection rule

We use `scripts/gen_maps.py` and take the first two eligible seeds in each row. All geometry seeds are distinct from one another and from prior batches.

| Family | Bordered | Wrapping |
| --- | --- | --- |
| Maze | 4001–4099 | 4101–4199 |
| Rooms | 4201–4299 | 4301–4399 |
| Open | 4401–4499 | 4501–4599 |

Apply the E3 solvability filter to the order-b forced-time table W (at least 99.9% of Protocol R tuples forced, maximum finite time at most 90). Apply the imitation study's simultaneous P5 rule to exact integer counts (at least 99% of Protocol R tuples with T_p5 at most 90). Also require finite T_p5 at most 100 for every Protocol R tuple, so an oracle has a guaranteed capture within the evaluation horizon. The candidate log retains failures. No learned policy or scripted team outcome enters selection.

For each accepted map, `pm_starts` uses the dedicated stream `startset-phase2-test-<map>` with seed zero. Each row has an evader and two ordered pursuer positions, both at shortest-path distance at least eight from the evader. IDs 0–199 also key the evaluation tie streams. Every policy and training seed reuses the same starts. We keep the exact simulator samples. The independent units for reporting training variation are training seeds.

## Reproducibility

Run from the repository root. The fast check uses only the Python standard library.

```bash
python3 scripts/phase2_maps.py --check
```

For a full regeneration, use the [Python setup](../../python/README.md) with NumPy and CMake, then run the following. Rebuilding computes the exact simultaneous-game tables in temporary storage. Any existing artifact must be byte-identical. Neither operation trains or evaluates a learned model.

```bash
cmake --build build/imit --target pm_ptable pm_oracle pm_starts --parallel 2
python3 scripts/phase2_maps.py --build --jobs 2
```

- [Test list](test_set.txt) gives one map path, start file path and P5 opponent per row. The original simulator reads the corresponding `configs/p5_<map>.txt` file to verify the adversary's table.
- [Candidate decisions](CANDIDATES.csv) and [accepted map statistics](STATS.csv) give the exact counts used by the eligibility rule. Protocol R counts both pursuer orders and allows coincident pursuers.
- The [oracle references](oracle/) record a simultaneous-game guarantee `T_start` and an oracle rollout time `T_episode` for every sampled start. Keep them out of learner inputs.
- [SHA-256 checksums](SHA256SUMS) are relative to the repository root and cover all maps, starts, simulator golden files, oracle references, the test list and both statistics tables.

The verifier reconstructs every playable graph using the simulator's wrap rule. It computes the sorted multiset of neighbor-degree lists, with each list sorted. Isomorphic graphs must share this signature, including copies translated or reflected on the grid. We require each new signature to differ from all earlier signatures. The verifier also recomputes shortest-path distances and the number of valid Protocol R tuples, checks every start ID and position, and checks each oracle capture against its guarantee.
