#!/bin/bash
# 3 interleaved repeats of every (arch, layout, threads) update config, k=2; then acting.
cd "$(dirname "$0")"
for r in 1 2 3; do
  for a in a b c; do for l in shared indep; do for t in 1 2 4; do
    ./bench $a $l $t 2 200 update | sed "s/^/rep=$r /"
  done; done; done
done > update_solo3.txt 2>&1
for a in a b c; do for l in shared indep; do for t in 1 4; do
  ./bench $a $l $t 2 200 act
done; done; done > act_solo.txt 2>&1
for k in 2 4; do ./bench a shared 1 $k 200 rebuild; done > rebuild.txt 2>&1
echo DONE > solo_done.flag
