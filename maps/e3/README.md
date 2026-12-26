# E3 maps: generated training maps, borderless maps and held-out test maps

E1 trained the three learners (Independent DQN, Shared DQN, VDN) on one map (`maps/loops_a.txt`). The ghosts
reached up to 0.97 capture there but failed on unseen maps. E3 trains the same three learners, with the same
learning rules, network and reward, on **24 generated maps**. It validates on **6 unseen generated maps** and
tests on **18 held-out maps** that are never trained on.

Every file here is produced by two scripts. They are deterministic, and re-running them reproduces or checks
every output:

```bash
python3 -I scripts/e3_maps.py        # maps, filter, P5 golden files, start sets, lists, STATS.tsv
python3 -I scripts/e3_baselines.py   # results/e3_baselines/ (scripted baselines, SELECTED.md)
```

Both use the binaries in `build/maps/src/app` by default (`--bin` to change). That build includes
`pm_mapcheck` and `pm_starts --map`.

## Contents

| Path | Contents |
|---|---|
| `maps/e3/train/*.txt` | 24 training maps, 4 per (family, border) |
| `maps/e3/val/*.txt` | 6 validation maps, 1 per (family, border) |
| `maps/e3/test/*.txt` | 6 in-family test maps, 1 per (family, border) |
| `maps/test_borderless/<name>_wrap.txt` | borderless versions of the six handcrafted maps (test only) |
| `maps/e3/train_maps.txt` | the `maps_file` list of the training maps |
| `maps/e3/val_set.txt` | the trainer's `val_set`: lines of the form `<map> <starts> P5` |
| `maps/e3/test_set.txt` | the 18 held-out test maps, in the same format |
| `maps/e3/starts/<map>_val.txt`, `<map>_test.txt` | protocol-R start sets (k = 2): 200 per validation map, 500 per test map |
| `maps/e3/starts/<map>_imit_train.txt`, `maps/e3/imit_train_set.txt` | protocol-R start sets of the 24 training maps (200 each, stream `startset-imit-train-<map>`) for the episodes of the oracle-imitation experiment (`results/imit/PROTOCOL.md`); written by `scripts/run_imit.sh` |
| `configs/p5_<map>.txt` | P5 golden files for every map listed here (48 files; 44 new, the 4 E1 files unchanged) |
| `maps/e3/STATS.tsv` | per-map statistics of every kept map (the table below), plus the table hash |
| `maps/e3/CANDIDATES.tsv` | every generated candidate, whether it passed the filter, and whether it was selected |
| `configs/e3_template.cfg`, `configs/e3_jobs.txt` | the E3 training configuration and its 12 jobs |
| `results/e3_baselines/` | scripted baselines on the validation and test maps, and `SELECTED.md` |

## Map families (`scripts/gen_maps.py`)

All maps are 20 x 29. Each family comes in two variants:
* **bordered** (`_b_`): a solid outer wall;
* **borderless** (`_nb_`): the layout is generated on the torus. Moving off an edge re-enters on the opposite
  edge wherever both edge cells are free (the simulator's wrap rule, `src/sim/maze.hpp`). Every borderless
  generated map has at least 2 horizontal and 2 vertical wrap edges.

| Family | Construction |
|---|---|
| `F_maze` | Braid maze: a perfect maze carved on the odd-cell lattice (1-wide corridors), with most dead ends then opened into loops. A random 12-30% of the lattice is blocked to keep n in range. |
| `F_rooms` | BSP rooms (4-8 wide, 3-6 high) with 1-cell walls. A connected subset of rooms is opened and joined by 1-2 cell doors (a spanning tree plus extra doors), with a few pillars. |
| `F_open` | An open arena with 20-35% of its cells covered by wall blocks and pillars. The borderless arena straddles both edges. |

Generator constraints, applied to every candidate:
* one connected component;
* 110 <= n <= 260;
* no isolated cell;
* default ghost starts at maze distance >= 8 from `p`.

The generator writes the 20 grid lines, then comment lines (`# family F_x seed S border yes|no`, then n, wall
fraction, wrap edges, dead ends and junctions). Output is a function of (family, border, seed). Every kept file
is byte-identical to `gen_maps.py --family F --border B --seed S --out FILE`; this was checked for all 36.

Generator commands (as run by `scripts/e3_maps.py`):

```bash
python3 -I scripts/gen_maps.py --family maze  --border yes --seed 1002 --out maps/e3/train/maze_b_s1002.txt
python3 -I scripts/gen_maps.py --family rooms --border no  --seed 2001 --out maps/e3/val/rooms_nb_s2001.txt
python3 -I scripts/gen_maps.py --family open  --border no  --seed 3001 --out maps/e3/test/open_nb_s3001.txt
```

**Seed ranges, disjoint per split:**

| Split | Seeds |
|---|---|
| train | 1001-1999 |
| validation | 2001-2999 |
| in-family test | 3001-3999 |

The existing `maps/gen` batch uses seeds 1-20 and overlaps none of them. Within each (split, family, border),
candidates are taken in seed order, and the first ones that pass the filter are kept.

### One map per (family, border)

`#` is a wall, `.` a free cell, `p` the default Pac-Man start and `G` the default ghost starts. In the
borderless maps, a free cell on an edge whose opposite edge cell is also free is a wrap edge.

`F_maze`, bordered (`train/maze_b_s1002`, n = 198) and borderless (`train/maze_nb_s1001`, n = 216, 8 wrap edges):

```
#############################    ##...............#...#.######
#...G..G#.....#####.........#    ##.#############.#.###.######
###.###.#.#.#.#########.#.#.#    ...#.....#.......#.#.....#...
###.#.....#.#.....#####.....#    ##.#.###.#.#######.#.###.#.##
###.#.#####.#.#.#########.###    .#...#.....#######.#.....#...
###.#.#####.....#####.....###    .###.#.###########.#####.####
###.#.#####.#########.#.#.###    ...#.......###.........#..G##
#...#.#####.#########.....###    ##.#####.#.#######.#.#.###.##
#.###.#####.#########.#######    ##......p#.#######...#...#.##
#.......###.#........G#####.#    ####.#####.#############.#.##
#.#####.###.#.#######.#####.#    ...#...###.#######...#...#.G.
#.#####.#...#.......#...#...#    ##.###.###.#######.#.#.#.####
#.#####.#.#########.#.#.###.#    ##...G.###.#####...#.#...####
#.#####...#.....#...#.#.....#    ######.###.#####.###.#.######
#.#####.###.###.#.###.#####.#    ######.....#.....###.#.######
#.#####.#..G#...#.#.........#    ########.#.#.#.#.###.#.######
#p#####.#.#.#.###.#.#######.#    ########.....#.#.###.G.######
#.#####...#.........#######.#    ##############.#.############
#############################    .###########...#.###.........
#############################    ############.###.###.#.######
```

`F_rooms`, bordered (`train/rooms_b_s1001`, n = 191) and borderless (`train/rooms_nb_s1001`, n = 196, 5 wrap edges):

```
#############################    ....#....#############.....G#
#########......#....#.......#    ....#....#############......#
#########......#............#    .....G...#############.......
#########......#....G.......#    ....#....#############.######
#########...........#.......#    #.#################....######
#############.###############    .........##########....######
#########............#......#    ..G.#....##########....######
#########......#....G#......#    ....#....##########....######
#########......#.....#......#    ....#....##########....######
#########......#.....#......#    ###################....######
################G.#.....#...#    ####################.########
################....G#......#    ###################G...#....#
#########################.###    ###################....#....#
#######################.....#    ###################....#.p..#
#######################..#..#    ....###############....###..#
#######################.....#    ....###############.####.....
#######################.....#    ....###############....#....#
#######################...#.#    ....###############.........#
#######################.p...#    ....###############....#....#
#############################    #..###################.######
```

`F_open`, bordered (`train/open_b_s1001`, n = 172) and borderless (`train/open_nb_s1001`, n = 201, 22 wrap edges):

```
#############################    .#....########.........#....#
#############################    ...#..########.........##.#..
#############################    G.....########.#.......##....
#############################    ....##########........###.###
#############################    ....##########.##...#.###..##
###..#.##.....##.G...########    ......########.....G#...#..##
###p.#.......G#......########    #############################
###.....####..##.....########    #############################
###...#..####..#.....########    #############################
###.........#..#.##..########    #############################
###.###.....#..#.##..########    #############################
###.###.......G..##..########    #############################
###............#...##########    ...###########....#.....p....
###.###........#....#########    .#.###########.G........##...
###.###.####...###...########    ......########....##....##.#.
###......##....###...########    ###...########........#####..
###....G...#....##...########    ##############.##............
###.............#....########    .####.########.##.#..##..###.
#############################    .####.########.###...####..#.
#############################    .#....########.....G.####.#..
```

The borderless arena on the right is one region: rows 12-19 continue into rows 0-5 across the top and bottom
edge, and columns 0 and 28 are joined across the side edge.

## Borderless versions of the handcrafted maps (`maps/test_borderless/`)

`wrap_version()` in `scripts/e3_maps.py` opens the outer wall like a classic Pac-Man tunnel.
* **Tunnel rows:** up to two rows r with (r, 1) and (r, 27) free. Cells (r, 0) and (r, 28) become free, and the
  wrap rule joins them.
* **Tunnel columns:** up to two columns c with (1, c) and (18, c) free. Cells (0, c) and (19, c) become free.
* Tunnels are chosen nearest the middle row (9.5) and column (14), at least 2 apart, so two tunnels are never
  side by side. Corners stay walls, and nothing else changes.

Every map got 2 + 2 tunnels (4 wrap edges, n + 8 cells) and stays 20 x 29 and connected. The comment line
names the tunnels.

| Map | Tunnel rows | Tunnel columns | n (bordered -> borderless) | Forced, protocol R | Max T (bordered -> borderless) | Filter |
|---|---|---|---|---|---|---|
| `loops_a_wrap` | 8, 11 | 12, 14 | 144 -> 152 | 1.000 | 55 -> 60 | pass |
| `loops_b_wrap` | 8, 11 | 12, 14 | 151 -> 159 | 1.000 | 50 -> 57 | pass |
| `branch_a_wrap` | 7, 11 | 12, 14 | 206 -> 214 | 1.000 | 66 -> 67 | pass |
| `vendored_wrap` | 9, 11 | 12, 14 | 286 -> 294 | **0.122** | 73 -> 103 | **fail** |
| `arena_pillars_wrap` | 9, 11 | 12, 14 | 462 -> 470 | 1.000 | 55 -> 90 | pass (max T exactly at the limit) |
| `choke_rooms_wrap` | 8, 11 | 12, 14 | 353 -> 361 | 1.000 | 60 -> 80 | pass |

**`vendored_wrap` fails the filter, and is kept as a descriptive test map.** On the bordered `vendored` every
state is forced (max 73). With the two side tunnels at rows 9 and 11, beside the ghost house, only 13.7% of all
states and 12.2% of protocol-R starts are forced. From most starts, two optimal ghosts cannot force capture
of P5 at all, so a capture rate below 1 on this map says nothing about a team's quality. Report it separately.

## Feasibility filter (`pm_mapcheck`, k = 2)

`src/app/pm_mapcheck.cpp` builds the order-(b) forced-time table W(p, a, b) behind P5: the number of steps
within which two ghosts force capture when Pac-Man commits first each step. It then reports:
* the graph statistics: n, edges, **cycle rank** = edges - n + 1, dead ends (degree 1), junctions (degree >= 3),
  wrap edges, diameter;
* the fraction of all non-terminal states that are forced;
* the protocol-R statistics: the forced fraction and the mean, median, p90 and max forced time;
* the table build time and the table hash.

**A map passes if:**
* every non-terminal state is forced, or at least 99.9% of protocol-R starts are forced; **and**
* the maximum forced capture time over protocol-R starts is at most **90**.

So an optimal two-ghost team captures P5 from every start within H = 100.

**Results:**
* 39 candidates were generated; 3 failed and were replaced. All three were bordered training mazes (`maze_b_s1001`,
  `maze_b_s1005`, `maze_b_s1006`), with max T of 100, 96 and 110; all their states were forced.
* Every kept generated map has all states forced.
* Selection keeps the first passing seeds, so the bordered maze family is slightly biased against the
  longest-pursuit layouts. The rejected ones are listed in `CANDIDATES.tsv`.

The P5 golden files were then written with `pm_ptable --build`. `scripts/e3_maps.py` checks that pm_ptable's
table hash equals pm_mapcheck's for every map. A second run of the script re-verified every golden file
(`pm_ptable` reported OK), and `pm_ptable --verify` checked the last two written (`arena_pillars_wrap`,
`choke_rooms_wrap`).

## Splits

| Split | Maps | Starts | Use |
|---|---|---|---|
| **train** | 24 generated: 4 x {maze, rooms, open} x {bordered, borderless}, seeds 1001-1007 | protocol R, drawn by the trainer | `maps_file=maps/e3/train_maps.txt` |
| **validation** | 6 generated, seed 2001 for each (family, border) | 200 per map, stream `startset-e3-val-<map>` | `val_set=maps/e3/val_set.txt`: checkpoint and baseline selection |
| **test, in-family** | 6 generated, seed 3001 for each (family, border) | 500 per map, stream `startset-e3-test-<map>` | held out |
| **test, handcrafted** | the six `maps/*.txt` | 500 per map, stream `startset-e3-test-<map>` | held out (new families) |
| **test, borderless handcrafted** | the six `maps/test_borderless/*_wrap.txt` | 500 per map, stream `startset-e3-test-<map>` | held out |

**Held-out test maps** (never trained on) are the six handcrafted maps, their borderless versions and the in-family
test maps: 18 maps, listed in `maps/e3/test_set.txt`.

**Start sets** are generated by `pm_starts --map FILE --stream NAME --count N --out FILE`: protocol R with k = 2,
where start i is the first accepted draw of `Stream(stream_key(NAME, 0, draw))`. `pm_starts --map ... --verify`
re-checked every file: byte-identical regeneration and every start valid. Validation and test sets are on
different maps, so they cannot overlap.

The E3 test sets for the handcrafted maps are new files in `maps/e3/starts/`. The E1 files in `maps/starts/`
are unchanged.

## Per-map statistics

From `maps/e3/STATS.tsv`:
* **forced** is the fraction of states with finite forced time;
* **mean T** and **max T** are over forced protocol-R starts;
* **build** is the table build time with 2 OpenMP threads on the shared 4-vCPU machine.

| split | map | family | border | n | cycle rank | dead ends | wrap edges | forced, all states | forced, protocol R | mean T | max T | build (s) | filter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | maze_b_s1002 | F_maze | yes | 198 | 11 | 7 | 0 | 1.000 | 1.000 | 48.4 | 76 | 2.65 | pass |
| train | maze_b_s1003 | F_maze | yes | 204 | 9 | 2 | 0 | 1.000 | 1.000 | 47.4 | 71 | 3.13 | pass |
| train | maze_b_s1004 | F_maze | yes | 193 | 8 | 7 | 0 | 1.000 | 1.000 | 52.7 | 80 | 2.57 | pass |
| train | maze_b_s1007 | F_maze | yes | 225 | 10 | 3 | 0 | 1.000 | 1.000 | 55.9 | 84 | 4.32 | pass |
| train | maze_nb_s1001 | F_maze | no | 216 | 11 | 2 | 8 | 1.000 | 1.000 | 58.2 | 85 | 3.59 | pass |
| train | maze_nb_s1002 | F_maze | no | 214 | 11 | 7 | 11 | 1.000 | 1.000 | 48.4 | 77 | 3.97 | pass |
| train | maze_nb_s1003 | F_maze | no | 234 | 10 | 1 | 9 | 1.000 | 1.000 | 52.5 | 82 | 5.52 | pass |
| train | maze_nb_s1004 | F_maze | no | 235 | 12 | 2 | 12 | 1.000 | 1.000 | 48.6 | 73 | 4.28 | pass |
| train | rooms_b_s1001 | F_rooms | yes | 191 | 112 | 0 | 0 | 1.000 | 1.000 | 32.9 | 48 | 2.67 | pass |
| train | rooms_b_s1002 | F_rooms | yes | 216 | 137 | 0 | 0 | 1.000 | 1.000 | 29.5 | 42 | 3.45 | pass |
| train | rooms_b_s1003 | F_rooms | yes | 231 | 131 | 0 | 0 | 1.000 | 1.000 | 35.1 | 57 | 4.94 | pass |
| train | rooms_b_s1004 | F_rooms | yes | 176 | 107 | 0 | 0 | 1.000 | 1.000 | 30.1 | 44 | 1.91 | pass |
| train | rooms_nb_s1001 | F_rooms | no | 196 | 109 | 0 | 5 | 1.000 | 1.000 | 30.3 | 48 | 2.47 | pass |
| train | rooms_nb_s1002 | F_rooms | no | 223 | 131 | 0 | 6 | 1.000 | 1.000 | 30.3 | 47 | 3.61 | pass |
| train | rooms_nb_s1003 | F_rooms | no | 154 | 89 | 0 | 4 | 1.000 | 1.000 | 31.6 | 44 | 1.20 | pass |
| train | rooms_nb_s1004 | F_rooms | no | 237 | 140 | 0 | 5 | 1.000 | 1.000 | 36.4 | 58 | 4.97 | pass |
| train | open_b_s1001 | F_open | yes | 172 | 88 | 4 | 0 | 1.000 | 1.000 | 26.4 | 39 | 1.42 | pass |
| train | open_b_s1002 | F_open | yes | 225 | 118 | 7 | 0 | 1.000 | 1.000 | 36.7 | 55 | 4.63 | pass |
| train | open_b_s1003 | F_open | yes | 210 | 101 | 9 | 0 | 1.000 | 1.000 | 30.9 | 48 | 2.86 | pass |
| train | open_b_s1004 | F_open | yes | 222 | 110 | 8 | 0 | 1.000 | 1.000 | 34.3 | 51 | 3.65 | pass |
| train | open_nb_s1001 | F_open | no | 201 | 92 | 7 | 22 | 1.000 | 1.000 | 31.4 | 45 | 2.60 | pass |
| train | open_nb_s1002 | F_open | no | 190 | 125 | 3 | 26 | 1.000 | 1.000 | 28.6 | 41 | 2.25 | pass |
| train | open_nb_s1003 | F_open | no | 163 | 90 | 4 | 16 | 1.000 | 1.000 | 25.2 | 37 | 1.10 | pass |
| train | open_nb_s1004 | F_open | no | 162 | 73 | 6 | 16 | 1.000 | 1.000 | 29.7 | 45 | 1.33 | pass |
| val | maze_b_s2001 | F_maze | yes | 203 | 10 | 0 | 0 | 1.000 | 1.000 | 52.7 | 81 | 2.32 | pass |
| val | maze_nb_s2001 | F_maze | no | 230 | 13 | 2 | 12 | 1.000 | 1.000 | 55.2 | 75 | 4.60 | pass |
| val | rooms_b_s2001 | F_rooms | yes | 170 | 96 | 0 | 0 | 1.000 | 1.000 | 33.8 | 46 | 1.96 | pass |
| val | rooms_nb_s2001 | F_rooms | no | 185 | 109 | 0 | 7 | 1.000 | 1.000 | 30.7 | 46 | 2.69 | pass |
| val | open_b_s2001 | F_open | yes | 186 | 105 | 3 | 0 | 1.000 | 1.000 | 26.6 | 40 | 2.43 | pass |
| val | open_nb_s2001 | F_open | no | 241 | 99 | 10 | 20 | 1.000 | 1.000 | 41.4 | 64 | 6.40 | pass |
| test | maze_b_s3001 | F_maze | yes | 217 | 10 | 1 | 0 | 1.000 | 1.000 | 54.1 | 78 | 2.92 | pass |
| test | maze_nb_s3001 | F_maze | no | 212 | 10 | 4 | 11 | 1.000 | 1.000 | 54.5 | 83 | 3.15 | pass |
| test | rooms_b_s3001 | F_rooms | yes | 159 | 89 | 0 | 0 | 1.000 | 1.000 | 32.1 | 44 | 1.18 | pass |
| test | rooms_nb_s3001 | F_rooms | no | 235 | 128 | 0 | 9 | 1.000 | 1.000 | 33.8 | 49 | 4.46 | pass |
| test | open_b_s3001 | F_open | yes | 204 | 115 | 4 | 0 | 1.000 | 1.000 | 33.4 | 45 | 2.80 | pass |
| test | open_nb_s3001 | F_open | no | 204 | 118 | 3 | 24 | 1.000 | 1.000 | 30.9 | 49 | 3.01 | pass |
| test_handcrafted | loops_a | handcrafted | yes | 144 | 4 | 0 | 0 | 1.000 | 1.000 | 36.0 | 55 | 0.76 | pass |
| test_handcrafted | loops_b | handcrafted | yes | 151 | 5 | 0 | 0 | 1.000 | 1.000 | 34.2 | 50 | 0.82 | pass |
| test_handcrafted | branch_a | handcrafted | yes | 206 | 1 | 23 | 0 | 1.000 | 1.000 | 41.6 | 66 | 2.30 | pass |
| test_handcrafted | vendored | handcrafted | yes | 286 | 31 | 0 | 0 | 1.000 | 1.000 | 52.2 | 73 | 7.47 | pass |
| test_handcrafted | arena_pillars | handcrafted | yes | 462 | 394 | 0 | 0 | 1.000 | 1.000 | 40.4 | 55 | 45.67 | pass |
| test_handcrafted | choke_rooms | handcrafted | yes | 353 | 247 | 0 | 0 | 1.000 | 1.000 | 42.9 | 60 | 19.99 | pass |
| test_borderless | loops_a_wrap | handcrafted | no | 152 | 8 | 0 | 4 | 1.000 | 1.000 | 44.1 | 60 | 0.97 | pass |
| test_borderless | loops_b_wrap | handcrafted | no | 159 | 9 | 0 | 4 | 1.000 | 1.000 | 40.4 | 57 | 0.91 | pass |
| test_borderless | branch_a_wrap | handcrafted | no | 214 | 5 | 22 | 4 | 1.000 | 1.000 | 42.0 | 67 | 2.38 | pass |
| test_borderless | vendored_wrap | handcrafted | no | 294 | 35 | 0 | 4 | 0.137 | 0.122 | 67.4 | 103 | 15.27 | **fail** |
| test_borderless | arena_pillars_wrap | handcrafted | no | 470 | 398 | 0 | 4 | 1.000 | 1.000 | 65.1 | 90 | 79.00 | pass |
| test_borderless | choke_rooms_wrap | handcrafted | no | 361 | 251 | 0 | 4 | 1.000 | 1.000 | 58.7 | 80 | 31.93 | pass |

The families differ in what they ask of the ghosts:
* **Mazes:** cycle rank 8-13 and forced times 47-58 on average (up to 85).
* **Rooms and arenas:** cycle rank 73-140, so they have many loops. The forced times are shorter: 25-41 on
  average, up to 64.
* **Borderless versions:** the handcrafted maps get longer pursuits (for example arena_pillars, mean 40 -> 65).

## Scripted baselines (`results/e3_baselines/`)

`pm_baselines` runs G0-G5 x eps {0, 0.1, 0.2, 0.3, 0.4, 0.5} against P5 on every validation map (200 starts)
and every test map (500 starts). Selection is on validation only: the highest mean capture over the six
validation maps (`SELECTED.md`).

**Selected: G4 with eps = 0, mean validation capture 0.0925.** The validation maps are hard for the scripted
teams:

| Validation map | G4, eps 0 |
|---|---|
| rooms_b_s2001 | 0.44 |
| open_b_s2001 | 0.065 |
| open_nb_s2001 | 0.035 |
| rooms_nb_s2001 | 0.01 |
| maze_b_s2001 | 0.005 |
| maze_nb_s2001 | 0.00 |

The next options are close: G4 eps 0.1 (0.088) and G3 eps 0.1 (0.078). With 200 starts per map, differences
this small are within noise.

On the test maps (reporting only), the selected rule's mean capture is:
* in-family: 0.304;
* handcrafted bordered: 0.109;
* handcrafted borderless: 0.030.

**Sanity check against E1:** G3 with eps 0.4 gets 0.408 on the new loops_a test starts, against 0.398 on the E1
test starts.

## Training configuration and cost

`configs/e3_template.cfg` is `configs/e1_template.cfg` with the following changes:

| Key | E3 value |
|---|---|
| `maps_file` | `maps/e3/train_maps.txt` |
| `opponent_mix` | `P5:0.5,P5eta:0.1:0.25,P3:0.25` |
| `val_set` | `maps/e3/val_set.txt` |
| `val_every` | 50000 |
| `steps` | 2000000 |
| `exclude_starts` | empty (no validation or test start lies on a training map) |

Every learning setting is identical to E1.

`configs/e3_jobs.txt` holds 3 arms x 4 seeds, interleaved by seed, with lr 3e-4. Run it with:

```bash
PM_TRAIN=build/final/src/app/pm_train scripts/run_queue.sh configs/e3_jobs.txt runs/e3 4 e3_template.cfg
```

The 4th argument, TEMPLATE, is new and defaults to `e1_template.cfg`. `PM_TRAIN` must name a `pm_train` with
multi-map support: `build/final` rebuilt from the current sources, or any current build such as
`build/e3/src/app/pm_train`. A binary built before the multi-map trainer rejects `maps_file` with
`config: unknown key`; `run_queue.sh` detects this and stops with exit 2 before starting any job.

**Measured with `build/maps/src/app/pm_train`** (one process at a time unless noted, `threads=1`; the machine
was shared, at load about 1 from other jobs):

| Quantity | Measured |
|---|---|
| P5 tables, 24 training maps | 422 MB, built in 125-135 s with 1 thread; loaded lazily, and all 24 were in use by step 10,000 |
| Plus the 6 validation maps | 527 MB, 162 s |
| Peak RSS | **548 MB** without validation, **640 MB** with a validation (all 30 tables) |
| 20,000 steps with one validation at the end | 249 s wall: 162 s table builds, 57 s validation (untrained, every episode times out; includes building the 6 validation tables) |
| Throughput after warm-up | **244 joint steps/s** for VDN, from (30k-step run) - (10k-step run): 20,000 steps in 81.9 s |
| Cost per update | VDN 15.7-16.4 ms; Shared 14.7 ms and Independent 17.5 ms (the latter two measured as two processes at once) |

Training is update-bound: one update per 4 steps, so about 4 ms per joint step. Stepping the environment
outside the updates took 2.4 s per 30,000 steps.

**Wall-time estimate for the 12 runs at 4 in parallel:**
1. **Per run:**
   * 498,750 updates x 15-17.5 ms = 2.1-2.4 h;
   * 40 validations of 1,200 episodes each, at most about 27 s apiece = 0.3 h;
   * table builds of about 3 min;
   * total about 2.5-2.8 h when not contended.
2. **Contention:** with 4 runs on 4 vCPUs, plus other jobs, expect 10-30% slower: about 2.8-3.6 h per run.
3. **Total:** 12 runs = 3 waves, so about **8.5-11 h**. E1, with 30 runs of 1M steps, took 9-10 h.
4. **Memory:** 4 x 0.65 GB = 2.6 GB peak, well within the 15 GiB.
