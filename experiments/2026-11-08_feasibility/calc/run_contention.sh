#!/bin/bash
# 4 concurrent 1-thread processes of the same config; 2 repeats each.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for r in 1 2; do
for cfg in "a shared" "b shared" "c shared" "a indep" "b indep"; do
  for p in 1 2 3 4; do ./bench $cfg 1 2 200 update | sed "s/^/rep=$r proc=$p /" & done
  wait
done
done > contention.txt 2>&1
# acting under contention (a shared, 2 ghosts)
for p in 1 2 3 4; do ./bench a shared 1 2 200 act | sed "s/^/proc=$p /" & done > act_contention.txt; wait
echo DONE > cont_done.flag
