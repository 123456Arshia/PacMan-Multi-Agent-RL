# E3: deviations from the pre-registered protocol

## 1. Futility stop after seed 1 (2026-11-10, 11:46 UTC)

**What changed.** The queue (`scripts/run_queue.sh configs/e3_jobs.txt runs/e3 4 e3_template.cfg`) was stopped before
it launched seeds 2 and 3. Seed 1 is completed for every arm (shared_s1 and independent_s1 are launched by hand with
the identical command line as soon as a slot frees), so E3 has **3 arms x 2 seeds = 6 runs** instead of 12.
Seeds 2 and 3 are deferred, not dropped: the runs are deterministic, and `configs/e3_jobs.txt` at commit 86d2536
reproduces them exactly.

**Why.** At 1.5-1.75M of 2M joint steps, all four first-wave runs (vdn_s0, shared_s0, independent_s0, vdn_s1) were at
the random-ghost level, and a diagnosis (no bug; below) showed the level is fixed by the opponent mix, so further seeds
of the same configuration carry almost no information while blocking about 6.5 h of the only 4 CPUs:

* training captures 8-18 per 1000 episodes from 150k steps on, flat; validation capture about 0 on all six maps;
  Q collapsed to about 0.007 with an action spread of about 0.001 (E1: about 0.35);
* on their own training maps the E3 policies equal untrained networks: 0/1600 episodes vs P5, 0-3% vs P3;
* uniformly random ghosts on the 24 training maps capture P5 0/2400 times, P3 0.4-0.5% and P5-eta(0.1) 3.1%: with the
  mix P5 0.5 / P5eta 0.25 / P3 0.25 that is about 9 per 1000, exactly the logged rate. About 90% of all captures come
  from P5-eta's random moves, so the TD targets carry almost no ghost-dependent signal. On loops_a (E1) random
  ghosts caught P5 about 1% of the time, enough to start the capture -> value -> capture bootstrap; on these maps
  nothing starts it.

**No bug.** Three independent code audits plus adversarial verification found none. The multi-map trainer given only
loops_a reproduces E1 shared_s0 byte for byte (60k steps, validation included), and 240,000 sampled replay rows from a
real 24-map run (mixed-map batches, 8,604 wrap moves) were re-derived independently with zero mismatches in walls,
positions, ctx, legal masks, n-step windows and rewards.

**Effect on the analysis.** n = 2 seeds per arm: every seed-level test in PROTOCOL.md section 6 is reported, but
none can reach significance (the protocol's degenerate/permutation rules apply), and the result is reported as
"6/6 runs at chance level". The CPU freed goes to the E3b pilot (`configs/e3b_pilot.cfg`, `runs/e3b/`), which is
outside this protocol and is reported separately.

**Completion marker.** Because the queue was stopped, `run_queue.sh` never wrote `runs/e3/ALL_DONE`. After the six
launched runs had all exited with code 0 (vdn_s0, shared_s0, independent_s0, vdn_s1, shared_s1, independent_s1), the
marker was written by hand exactly as `run_queue.sh` would (a copy of `exit_codes.txt`), so that `scripts/eval_e3.py`
accepts the evaluation. The evaluation then lists vdn_s2, vdn_s3, shared_s2, shared_s3, independent_s2 and
independent_s3 as missing (deferred), as section 1 above states.
