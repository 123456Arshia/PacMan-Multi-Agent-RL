# Gate G4 pilot (complete)

loops_a, 2 ghosts vs the minimax evader P5, H = 100, lr 3e-4, 1,000,000 joint steps, defaults of configs/e1_template.cfg
(3-step returns, target copy every 100 updates). Validation: maps/starts/loops_a_val.txt, eps 0.
Frozen scripted baseline on the same starts: G3 with epsilon 0.4, 0.428 (results/baselines/SELECTED.md).

| Run | Status | Last validation step | Capture at 250k / 500k / 750k / last | Best |
|---|---|---|---|---|
| vdn_s0 | FAILED_divergence | 950,000 | 0.014 / 0.426 / 0.726 / 0.896 | 0.896 |
| vdn_s1 | OK | 1,000,000 | 0.006 / 0.006 / 0.000 / 0.006 | 0.036 |
| shared_s0 | OK | 1,000,000 | 0.028 / 0.092 / 0.522 / 0.680 | 0.680 |
| shared_s1 | OK | 1,000,000 | 0.080 / 0.504 / 0.576 / 0.678 | 0.692 |
| independent_s0 | OK | 1,000,000 | 0.014 / 0.024 / 0.050 / 0.480 | 0.554 |
| independent_s1 | OK | 1,000,000 | 0.002 / 0.006 / 0.044 / 0.004 | 0.044 |

vdn_s0 was stopped at 963,040 steps by the old one-update divergence guard (one batch at Q_tot = -1.0047, loss 0.0012)
while its validation capture was 0.896; the guard now requires 1,000 consecutive out-of-range updates (commit e2060e3).

Gate G4 condition (at least 0.05 in at least one seed): met. Budget rule: no B below 1M has every arm at 0.05 or more,
so the E1 budget is 1M joint steps. Seeds are strongly bimodal (some never take off), so between-seed SD is large.
