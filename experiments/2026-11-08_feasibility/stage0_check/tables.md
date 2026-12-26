# wf3_check: P5 on vendored, k=2 (computed numbers only)
Source: p5.cpp (includes copied sim.cpp from wf2_heur); logs sim.log, eval.log, ropt.log; CSVs sim.csv, eval.csv, ropt.csv.

P5 definition used: value(o) = min over joint ghost replies (a',b') of [0 if capture else T_b(o,a',b')], T_b = k=2 order-(b) forced capture time;
argmax over Pac-Man options (STAY + legal moves), ties uniform (reservoir sampling on the episode RNG). Check: max_o value(o)+1 == T_b(s) on all 23,230,350 non-terminal ordered states (0 mismatches).
T_b recomputed in sim.cpp indexing: protocol-R ordered starts 18,079,854, all forcing, mean 52.1962, max 73, default start 46.

## (2) Simulation, G2 vs P, protocol R, 500 episodes (seed i), k=2, vendored
| Pac-Man | cap<=100 | cap<=150 | cap<=200 | cap<=500 | median T (captured) |
|---|---|---|---|---|---|
| P3 | 348/500 (0.696) | 368/500 (0.736) | 380/500 (0.760) | 404/500 (0.808) | 28.0 |
| P5 | 0/500 (0.000) | 0/500 | 0/500 | 0/500 | n/a |
P3 row reproduces wf2_heur results.csv (cap200 380, cap500 404, median 28.0, rmst500 138.93). P5 tie steps: 5089/250000.

## (3) Exact policy evaluation G2 vs P (P(capture within H))
| Pac-Man | H | exact mean over all 18,079,854 protocol-R ordered starts | exact mean over the 500 seed starts |
|---|---|---|---|
| P3 | 50 | 0.665154 | 0.662790 |
| P3 | 100 | 0.719721 | 0.720168 |
| P3 | 150 | 0.746322 | 0.746580 |
| P3 | 200 | 0.765320 | 0.765276 |
| P5 | 50/100/150/200 | 0.000269 (same at all four H) | 0.000000 |

## (4) R-opt(P5) (ghosts know P5's policy, maximise P(capture within H)); P3 for reference
| H | R-opt(P5) exact R-mean | frac starts ==1 | R-opt(P3) exact R-mean |
|---|---|---|---|
| 30 | 0.039549 | 0.036980 | 0.888717 |
| 50 | 0.383681 | 0.323453 | 1.000000 |
| 60 | 0.752691 | 0.721453 | 1.000000 |
| 70 | 0.999172 | 0.996893 | 1.000000 |
| 73 | 0.999994 (min 0.750082) | 0.999737 | 1.000000 |
| 74 | 1.000000 (rounded; min 0.973855) | 0.999946 | 1.000000 |
| 75 | 1.000000 (min 1.000000) | 1.000000 | 1.000000 |
| 100 | 1.000000 (min 1.000000) | 1.000000 | 1.000000 |
