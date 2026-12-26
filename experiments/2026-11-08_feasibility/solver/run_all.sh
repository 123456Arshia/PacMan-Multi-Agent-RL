#!/bin/bash
# Full pipeline: R-game k=1,2 + R-opt k=1 (H=200,500), then R-opt k=2 (H=200,500).
cd /tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_solver
M=../wf2_maps/maps
: > final/timing.txt
for m in loops_a loops_b branch_a vendored choke_rooms arena_pillars; do
  v=0; [ $m = vendored ] && v=1
  s=$(date +%s); ./solver $M/$m.txt $m $v g1,g2,m1,checkp4 > final/$m.game_m1.out 2> final/$m.game_m1.err
  echo "$m game+m1 wall $(( $(date +%s) - s ))s" >> final/timing.txt
done
for m in loops_a loops_b branch_a vendored choke_rooms arena_pillars; do
  v=0; [ $m = vendored ] && v=1
  s=$(date +%s); ./solver $M/$m.txt $m $v m2 200,500 > final/$m.m2.out 2> final/$m.m2.err
  echo "$m m2 wall $(( $(date +%s) - s ))s" >> final/timing.txt
done
echo ALLDONE >> final/timing.txt
