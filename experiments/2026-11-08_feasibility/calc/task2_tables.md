## T2.1 Update cost, k=2, B=64 joint transitions (solo; median of 3 runs, each run's mean over >=200 timed updates; [min-max of run means])

| network | params / net | layout | nets x samples per forward | 1 thread ms | 2 threads ms | 4 threads ms | 4-thread speed-up |
|---|---|---|---|---|---|---|---|
| (a) CNN-proposed | 180,645 | SHARED/VDN | 1 x 128 | 40.43 [35.89-47.52] | 23.66 [20.25-25.67] | 19.18 [15.52-47.05] | 2.11x |
| (a) CNN-proposed | 180,645 | INDEPENDENT | 2 x 64 | 43.49 [38.18-45.16] | 28.69 [25.46-30.32] | 22.51 [19.01-298.57] | 1.93x |
| (b) CNN-lite | 88,389 | SHARED/VDN | 1 x 128 | 10.20 [9.37-10.23] | 8.02 [7.16-9.83] | 6.64 [5.52-6.90] | 1.54x |
| (b) CNN-lite | 88,389 | INDEPENDENT | 2 x 64 | 7.96 [7.88-11.70] | 8.10 [6.49-8.88] | 6.68 [5.54-33.33] | 1.19x |
| (c) MLP | 812,549 | SHARED/VDN | 1 x 128 | 10.51 [9.14-12.35] | 6.96 [6.23-8.59] | 6.53 [4.67-7.11] | 1.61x |
| (c) MLP | 812,549 | INDEPENDENT | 2 x 64 | 15.60 [15.51-16.51] | 11.15 [10.77-13.49] | 8.94 [7.08-173.82] | 1.75x |

## T2.2 Four concurrent 1-thread processes (same config in all 4; (a): 5 repeats -> 20 process means, others: 2 repeats -> 8)

| network | layout | solo 1-thread ms (median) | concurrent ms per process: median [min-max] | slowdown | aggregate updates/s (4 procs) |
|---|---|---|---|---|---|
| (a) CNN-proposed | shared | 40.43 | 93.78 [40.95-99.71] | 2.32x | 42.7 |
| (a) CNN-proposed | indep | 43.49 | 85.74 [68.20-94.75] | 1.97x | 46.7 |
| (b) CNN-lite | shared | 10.20 | 21.70 [17.90-23.52] | 2.13x | 184.3 |
| (b) CNN-lite | indep | 7.96 | 16.99 [16.05-20.30] | 2.13x | 235.5 |
| (c) MLP | shared | 10.51 | 23.44 [19.65-24.94] | 2.23x | 170.7 |

Solo 1-thread checks run between the contention repeats: (a) shared 35.4, 35.8, 46.3 ms; (a) indep 36.1, 46.8, 35.4 ms.

## T2.3 Acting inference (no grad, forward + legal-masked argmax, ms per joint step)

Median of 3 runs [min-max]. SHARED: one forward on [g,5,20,29]; INDEPENDENT: g forwards on [1,5,20,29] (one per ghost network).

| network | layout | 2 ghosts, 1 thr | 4 ghosts, 1 thr | 2 ghosts, 4 thr | 4 ghosts, 4 thr |
|---|---|---|---|---|---|
| (a) CNN-proposed | shared | 0.204 [0.199-0.209] | 0.282 [0.258-0.284] | 0.274 [0.226-2.976] | 6.115 [0.242-10.814] |
| (a) CNN-proposed | indep | 0.245 [0.232-0.255] | 0.461 [0.448-0.530] | 0.260 [0.198-2.368] | 0.534 [0.421-7.216] |
| (b) CNN-lite | shared | 0.103 [0.103-0.105] | 0.123 [0.115-0.126] | 0.358 [0.354-10.844] | 0.175 [0.174-0.183] |
| (b) CNN-lite | indep | 0.102 [0.097-0.103] | 0.189 [0.186-0.205] | 0.113 [0.094-0.120] | 0.218 [0.200-0.245] |
| (c) MLP | shared | 0.150 [0.129-0.174] | 0.315 [0.263-0.318] | 0.044 [0.039-0.051] | 0.069 [0.063-0.070] |
| (c) MLP | indep | 0.296 [0.294-0.377] | 0.724 [0.586-0.759] | 0.100 [0.098-3.132] | 0.189 [0.186-0.226] |

Under 4-process contention, (a) shared, 1 thread: 2 ghosts 0.4245-0.5247 ms, 4 ghosts 0.5078-0.7016 ms per joint step.

## T2.4 Observation rebuild proxy (C++ fill of float tensors from compact entries, 1 thread)

| k | ms per batch (s_t and s_{t+1}, 64 x k observations each, + legal masks) |
|---|---|
| 2 | 0.1889 |
| 4 | 0.2594 |

## T2.5 Wall-time ESTIMATES (hours) = updates x update_ms + joint_steps x act_ms + updates x rebuild_ms; environment stepping NOT included

updates = (joint_steps - 5000 warm-up) / f, f = 4 (1 update per 4 joint steps) or 1. Acting forward assumed on every joint step (upper bound; epsilon-random steps could skip it). rebuild_ms = 0.189 (k=2 proxy). 'par4' = per-run time when 4 runs share the machine at 1 thread each (update time from the concurrent measurement; acting time = solo 1-thread value x the measured (a) acting slowdown under contention, if measured, else x1).

Measured acting slowdown under contention ((a) shared, 2 ghosts): x2.10.

| network | layout | mode | f | 100k | 200k | 300k |
|---|---|---|---|---|---|---|
| (a) CNN-proposed | shared | 1thr | 1/4 | 0.27 | 0.56 | 0.85 |
| (a) CNN-proposed | shared | 1thr | 1/1 | 1.08 | 2.21 | 3.35 |
| (a) CNN-proposed | shared | 4thr | 1/4 | 0.13 | 0.27 | 0.41 |
| (a) CNN-proposed | shared | 4thr | 1/1 | 0.52 | 1.06 | 1.60 |
| (a) CNN-proposed | shared | par4 | 1/4 | 0.63 | 1.30 | 1.96 |
| (a) CNN-proposed | shared | par4 | 1/1 | 2.49 | 5.11 | 7.74 |
| (a) CNN-proposed | indep | 1thr | 1/4 | 0.29 | 0.61 | 0.92 |
| (a) CNN-proposed | indep | 1thr | 1/1 | 1.16 | 2.38 | 3.60 |
| (a) CNN-proposed | indep | 4thr | 1/4 | 0.16 | 0.32 | 0.49 |
| (a) CNN-proposed | indep | 4thr | 1/1 | 0.61 | 1.24 | 1.88 |
| (a) CNN-proposed | indep | par4 | 1/4 | 0.58 | 1.19 | 1.80 |
| (a) CNN-proposed | indep | par4 | 1/1 | 2.28 | 4.68 | 7.08 |
| (b) CNN-lite | shared | 1thr | 1/4 | 0.07 | 0.15 | 0.22 |
| (b) CNN-lite | shared | 1thr | 1/1 | 0.28 | 0.57 | 0.86 |
| (b) CNN-lite | shared | 4thr | 1/4 | 0.05 | 0.10 | 0.15 |
| (b) CNN-lite | shared | 4thr | 1/1 | 0.18 | 0.38 | 0.57 |
| (b) CNN-lite | shared | par4 | 1/4 | 0.15 | 0.31 | 0.47 |
| (b) CNN-lite | shared | par4 | 1/1 | 0.58 | 1.20 | 1.81 |
| (b) CNN-lite | indep | 1thr | 1/4 | 0.06 | 0.12 | 0.18 |
| (b) CNN-lite | indep | 1thr | 1/1 | 0.22 | 0.45 | 0.68 |
| (b) CNN-lite | indep | 4thr | 1/4 | 0.05 | 0.10 | 0.15 |
| (b) CNN-lite | indep | 4thr | 1/1 | 0.18 | 0.38 | 0.57 |
| (b) CNN-lite | indep | par4 | 1/4 | 0.12 | 0.24 | 0.37 |
| (b) CNN-lite | indep | par4 | 1/1 | 0.46 | 0.94 | 1.43 |
| (c) MLP | shared | 1thr | 1/4 | 0.07 | 0.15 | 0.23 |
| (c) MLP | shared | 1thr | 1/1 | 0.29 | 0.59 | 0.89 |
| (c) MLP | shared | 4thr | 1/4 | 0.05 | 0.10 | 0.15 |
| (c) MLP | shared | 4thr | 1/1 | 0.18 | 0.37 | 0.56 |
| (c) MLP | shared | par4 | 1/4 | 0.16 | 0.34 | 0.51 |
| (c) MLP | shared | par4 | 1/1 | 0.63 | 1.30 | 1.96 |
| (c) MLP | indep | 1thr | 1/4 | 0.11 | 0.23 | 0.35 |
| (c) MLP | indep | 1thr | 1/1 | 0.42 | 0.87 | 1.32 |
| (c) MLP | indep | 4thr | 1/4 | 0.07 | 0.14 | 0.21 |
| (c) MLP | indep | 4thr | 1/1 | 0.25 | 0.51 | 0.77 |

For 'par4' the 4 runs finish together, so 4 seeds cost the per-run time shown; for '4thr' 4 seeds run sequentially cost 4x the value shown.
