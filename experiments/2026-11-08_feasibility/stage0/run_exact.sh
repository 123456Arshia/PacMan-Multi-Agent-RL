#!/bin/bash
cd /tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf3_stage0
echo "map,P,H,V_prot_exact_mean,V_samp500_mean,V_prot_min,V_default,seconds" > ropt_k2.csv
echo "map,P,G,H,V_prot_exact_mean,V_samp500_mean,V_default,rmst100_prot_exact,rmst100_samp500,rmst150_prot_exact,rmst150_samp500,seconds" > eval_k2.csv
: > timing.txt
for mi in 1 0 4 3 2; do for P in 3 5; do s=$(date +%s); ./stage0 ropt $mi $P 2>> ropt.err; echo "ropt $mi P$P $(( $(date +%s)-s ))s" >> timing.txt; done; done
for mi in 1 0; do for P in 3 5; do for G in 2 5; do s=$(date +%s); ./stage0 eval $mi $P $G 2>> eval.err; echo "eval $mi P$P G$G $(( $(date +%s)-s ))s" >> timing.txt; done; done; done
echo DONE >> timing.txt
