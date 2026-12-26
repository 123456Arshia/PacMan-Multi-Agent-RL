# Credible scripted baseline for E1 (frozen 2026-11-09, before any learned policy was evaluated)

Selection rule (EXPERIMENT_PLAN 5.3): the best (rule, epsilon) over G1-G5 x epsilon {0, 0.1, ..., 0.5}
on the loops_a validation starts (maps/starts/loops_a_val.txt) against P5, H = 100.

Selected: **G3 (Voronoi team rule), epsilon = 0.4**, validation capture 0.428 (214/500).
Runner-up: G5 at epsilon 0.4, 0.418. Deterministic (epsilon 0) best: G1, 0.298.
Source: loops_a_P5_val.csv (pm_baselines, commit 754ef76).
H1 is judged on the loops_a test starts against this frozen choice.
