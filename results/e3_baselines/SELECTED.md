# E3 scripted baseline: selection on validation

Written by `python3 -I scripts/e3_baselines.py` (pm_baselines, G0-G5 x eps {0, 0.1, 0.2, 0.3, 0.4, 0.5} vs P5, one episode per start, eval-ties seed 0, H = 100, k = 2). Selection uses the six validation maps only (`maps/e3/val_set.txt`, 200 protocol-R starts each): the highest mean capture rate over the six maps; ties go to the lower mean RMST, then the earlier rule, then the smaller eps. Test maps were run with the same grid for reporting only and played no part in the choice.

## Selected: **G4 with eps = 0**

Mean validation capture **0.0925** (mean RMST 95.38).

| Validation map | capture |
|---|---|
| maze_b_s2001 | 0.005 |
| maze_nb_s2001 | 0.000 |
| rooms_b_s2001 | 0.440 |
| rooms_nb_s2001 | 0.010 |
| open_b_s2001 | 0.065 |
| open_nb_s2001 | 0.035 |

## Top 10 (rule, eps) on validation

| rank | rule | eps | mean capture | mean RMST |
|---|---|---|---|---|
| 1 | G4 | 0 | 0.0925 | 95.38 |
| 2 | G4 | 0.1 | 0.0883 | 95.76 |
| 3 | G3 | 0.1 | 0.0775 | 96.61 |
| 4 | G3 | 0.2 | 0.0667 | 96.64 |
| 5 | G4 | 0.2 | 0.0633 | 96.77 |
| 6 | G5 | 0.1 | 0.0625 | 97.03 |
| 7 | G2 | 0.1 | 0.0608 | 96.98 |
| 8 | G5 | 0.2 | 0.0600 | 97.14 |
| 9 | G2 | 0 | 0.0592 | 96.62 |
| 10 | G5 | 0 | 0.0583 | 96.91 |

## Best eps per rule on validation

| rule | best eps | mean capture | capture at eps 0 |
|---|---|---|---|
| G0 | 0 | 0.0000 | 0.0000 |
| G1 | 0.2 | 0.0158 | 0.0133 |
| G2 | 0.1 | 0.0608 | 0.0592 |
| G3 | 0.1 | 0.0775 | 0.0467 |
| G4 | 0 | 0.0925 | 0.0925 |
| G5 | 0.1 | 0.0625 | 0.0583 |

## Selected baseline on the held-out test maps (reporting only)

500 protocol-R starts per map (`maps/e3/test_set.txt`). 'best of grid' is the best (rule, eps) for that map alone, chosen on the test starts, so it is an optimistic reference, not a baseline.

| Test map | G4 eps 0 | best of grid (rule, eps) |
|---|---|---|
| maze_b_s3001 | 0.176 | 0.418 (G3, 0.2) |
| maze_nb_s3001 | 0.008 | 0.034 (G3, 0.3) |
| rooms_b_s3001 | 0.542 | 0.542 (G4, 0) |
| rooms_nb_s3001 | 0.502 | 0.502 (G4, 0) |
| open_b_s3001 | 0.006 | 0.012 (G2, 0.2) |
| open_nb_s3001 | 0.588 | 0.606 (G4, 0.1) |
| loops_a | 0.080 | 0.408 (G3, 0.4) |
| loops_b | 0.092 | 0.574 (G3, 0.4) |
| branch_a | 0.464 | 0.846 (G3, 0.3) |
| vendored | 0.000 | 0.000 (G0, 0) |
| arena_pillars | 0.016 | 0.016 (G4, 0) |
| choke_rooms | 0.000 | 0.004 (G3, 0.2) |
| loops_a_wrap | 0.040 | 0.042 (G3, 0) |
| loops_b_wrap | 0.030 | 0.054 (G5, 0.4) |
| branch_a_wrap | 0.108 | 0.158 (G5, 0.3) |
| vendored_wrap | 0.000 | 0.002 (G3, 0.3) |
| arena_pillars_wrap | 0.000 | 0.000 (G0, 0) |
| choke_rooms_wrap | 0.000 | 0.000 (G0, 0) |

| Test group | maps | mean capture of the selected baseline |
|---|---|---|
| in-family (generated) | 6 | 0.304 |
| handcrafted (bordered) | 6 | 0.109 |
| handcrafted borderless | 6 | 0.030 |

Files: `val_<map>.csv`, `test_<map>.csv` (one row per rule and eps), `val_summary.csv`, `test_summary.csv` (capture per map and the means).
