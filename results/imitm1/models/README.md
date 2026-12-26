# Final models of experiment M1 kept in the repository

The run directory (`runs/imitm1`) is local and not tracked. These two files are copies of the final
models that the next step (RL initialisation) needs:

* `wd_last.pt`: wide network (1,391,492 parameters), DAgger, after round 6 (`runs/imitm1/wd/last.pt`).
* `bd_last.pt`: existing network (88,357 parameters), DAgger, after round 6 (`runs/imitm1/bd/last.pt`).

`SHA256SUMS` holds their checksums. The other models (base trainings, controls, per-round models) are
not kept; they can be rebuilt with `scripts/run_imitm1.sh`.
