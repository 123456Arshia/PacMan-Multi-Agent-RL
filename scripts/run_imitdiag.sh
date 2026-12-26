#!/usr/bin/env bash
# Diagnostics of the oracle-imitation experiment (results/imitdiag/PROTOCOL.md). Resumable: every
# job is skipped when its final output exists. Run from the repository root.
#
#   scripts/run_imitdiag.sh [--bin DIR] [--out DIR] [--work DIR] [--jobs P]
#                           [--tables DIR] [--data DIR] [--reg DIR] [--stages "..."] [--smoke]
#
#   --bin     directory holding pm_imit                              (default build/imitdiag/src/app)
#   --out     results: CSVs and text files are committed; OUT/logs/*.log stay local, because
#             .gitignore ignores *.log                               (default results/imitdiag)
#   --work    model directories                                      (default runs/imitdiag; never committed)
#   --tables  sim-table cache of the imitation experiment            (default runs/imit/tables)
#   --data    labelled state sets of the imitation experiment        (default runs/imit/data)
#   --reg     model directories of the registered imitation runs     (default runs/imit/models)
#   --jobs    processes at a time, one thread each                   (default 4)
#   --stages  subset of: d1 pool1 eval1 pool2 eval2 report           (default: all, in this order)
#   --smoke   tiny sizes (2 epochs, 1 round); refuses the registered --out / --work
#
# Stages
#   d1      D1: pm_imit obsdiag on the 24 training maps -> OUT/d1/
#   pool1   D2 main arms (4-map subset and single map, both heads) and the 24-map DAgger run
#   eval1   state metrics and benchmark episodes of the D2 runs; picks the best architecture
#           (OUT/BEST_ARCH) by the pre-registered rule
#   pool2   D3 on the 4-map subset (existing architecture, best architecture) and the D2 arm
#           s1w2 (wider, first conv stride 1)
#   eval2   state metrics and episodes of the pool2 D2 runs; the 24-map DAgger models on the
#           training and VALIDATION maps
#   report  scripts/imitdiag_report.py -> OUT/TABLES.md
# Test maps are never read.
set -euo pipefail

BIN=build/imitdiag/src/app
OUT=results/imitdiag
WORK=runs/imitdiag
TABLES=runs/imit/tables
DATA=runs/imit/data
REG=runs/imit/models
JOBS=4
STAGES="d1 pool1 eval1 pool2 eval2 report"
SMOKE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --tables) TABLES=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --reg) REG=$2; shift 2;;
    --jobs) JOBS=$2; shift 2;;
    --stages) STAGES=$2; shift 2;;
    --smoke) SMOKE=1; shift;;
    *) echo "run_imitdiag.sh: unknown argument $1" >&2; exit 2;;
  esac
done

# --- the pre-registered settings (results/imitdiag/PROTOCOL.md) ------------------------------
OBS=ego+dist
SEED=0
SUB4=results/imitdiag/lists/sub4_set.txt      # 4 training maps
SINGLE=results/imitdiag/lists/single_set.txt  # 1 training map
TRAIN_LIST=maps/e3/train_maps.txt             # 24 training maps
TRAIN_SET=maps/e3/imit_train_set.txt
VAL_SET=maps/e3/val_set.txt
LIMIT=100                                     # benchmark starts per map in D2 / D3 episodes
E_BASE40=40; E_BASE200=200; E_WIDE=60; E_S1=60; E_S1W2=30
ROUNDS=4; ROUND_EPOCHS=8; STARTS=100          # D3 on the subset
FULL_ROUNDS=4; FULL_ROUND_EPOCHS=10; FULL_STARTS=50

if [ "$SMOKE" = 1 ]; then
  case "$OUT" in results/imitdiag|results/imitdiag/|./results/imitdiag)
    echo "run_imitdiag.sh: --smoke must not write to results/imitdiag (pass --out)" >&2; exit 2;; esac
  case "$WORK" in runs/imitdiag|runs/imitdiag/|./runs/imitdiag)
    echo "run_imitdiag.sh: --smoke must not use runs/imitdiag (pass --work)" >&2; exit 2;; esac
  E_BASE40=2; E_BASE200=2; E_WIDE=2; E_S1=2; E_S1W2=2
  ROUNDS=1; ROUND_EPOCHS=1; STARTS=5; FULL_ROUNDS=1; FULL_ROUND_EPOCHS=1; FULL_STARTS=2; LIMIT=5
  TRAIN_LIST=$SUB4; TRAIN_SET=$SUB4
fi
mkdir -p "$OUT"/{d1,d2,d3,logs} "$WORK"/{d2,d3}
PM_IMIT=$BIN/pm_imit
[ -x "$PM_IMIT" ] || { echo "run_imitdiag.sh: $PM_IMIT not found" >&2; exit 1; }
export OUT WORK TABLES DATA REG PM_IMIT OBS SEED LIMIT SUB4 SINGLE

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
has_stage() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }

# The arm's training keys. s1w2: wider and the first conv with stride 1.
arm_args() {
  case "$1" in
    base40)  echo "epochs=$E_BASE40 lr_final=1e-4 eval_every=1";;
    base200) echo "epochs=$E_BASE200 lr_final=3e-4 eval_every=5";;
    wide)    echo "epochs=$E_WIDE lr_final=1e-4 eval_every=5 width=4 fc=256";;
    s1)      echo "epochs=$E_S1 lr_final=1e-4 eval_every=5 arch=s1";;
    s1w2)    echo "epochs=$E_S1W2 lr_final=1e-4 eval_every=5 arch=s1 width=2 fc=256";;
    *) echo "unknown arm $1" >&2; exit 2;;
  esac
}
arch_args() { # the network keys of an arm, for pm_imit dagger
  case "$1" in
    base40|base200) echo "";;
    wide) echo "width=4 fc=256";;
    s1) echo "arch=s1";;
    s1w2) echo "arch=s1 width=2 fc=256";;
  esac
}
set_of() { case "$1" in m4) echo "$SUB4";; m1) echo "$SINGLE";; esac; }

# One D2 training: <maps m4|m1> <arm> <head>.
d2_job() {
  local maps=$1 arm=$2 head=$3 name=${1}_${2}_${3}
  local dir=$WORK/d2/$name
  if [ -f "$dir/train.txt" ]; then return 0; fi
  rm -rf "$dir"; mkdir -p "$dir"
  # shellcheck disable=SC2046
  "$PM_IMIT" train head="$head" obs="$OBS" seed="$SEED" threads=1 lr=1e-3 \
    train_maps="$(set_of "$maps")" data_dir="$DATA" out_dir="$dir" $(arm_args "$arm") \
    > "$OUT/logs/d2_$name.log" 2>&1
  mkdir -p "$OUT/d2/$name"
  cp "$dir/train_log.csv" "$dir/train.txt" "$OUT/d2/$name/"
}
# State metrics and benchmark episodes of one model: <label> <model> <set file> <out prefix>.
eval_job() {
  local label=$1 model=$2 set=$3 prefix=$4
  if [ ! -f "$prefix.states.csv" ]; then
    "$PM_IMIT" states model="$model" name="$label" split=train maps="$set" data_dir="$DATA" \
      out="$prefix.states.csv.tmp" 2>> "$OUT/logs/eval.log"
    mv "$prefix.states.csv.tmp" "$prefix.states.csv"
  fi
  if [ ! -f "$prefix.episodes.csv" ]; then
    "$PM_IMIT" episodes set="$set" split=train policies="$label=imit:$model" opponents=P5 \
      tables="$TABLES" limit="$LIMIT" out="$prefix.episodes.csv.tmp" 2>> "$OUT/logs/eval.log"
    mv "$prefix.episodes.csv.tmp" "$prefix.episodes.csv"
  fi
}
# One DAgger run: <name> <set file> <init snapshot> <rounds> <round epochs> <starts> <head> [net keys...].
dagger_job() {
  local name=$1 set=$2 init=$3 rounds=$4 repochs=$5 starts=$6 head=$7; shift 7
  local dir=$WORK/d3/$name
  if [ -f "$dir/dagger.txt" ]; then return 0; fi
  rm -rf "$dir"; mkdir -p "$dir"
  "$PM_IMIT" dagger head="$head" obs="$OBS" seed="$SEED" threads=1 train_set="$set" \
    data_dir="$DATA" tables="$TABLES" out_dir="$dir" init="$init" rounds="$rounds" \
    round_epochs="$repochs" round_lr=5e-4 round_lr_final=1e-4 starts_per_round="$starts" \
    eval_limit="$LIMIT" "$@" > "$OUT/logs/d3_$name.log" 2>&1
  mkdir -p "$OUT/d3/$name"
  cp "$dir/dagger_log.csv" "$dir/dagger_bench.csv" "$dir/dagger.txt" "$OUT/d3/$name/"
}
export -f d2_job eval_job dagger_job arm_args arch_args set_of
export E_BASE40 E_BASE200 E_WIDE E_S1 E_S1W2

# Runs the lines of a job file, JOBS at a time. A failing job stops the stage.
run_pool() { xargs -r -P "$JOBS" -I{} bash -c '{}' < "$1"; }

T0=$(date +%s)

if has_stage d1; then
  if [ ! -f "$OUT/d1/obs_check.txt" ] || ! grep -q '^failed_checks' "$OUT/d1/obs_check.txt"; then
    log "D1: observation sufficiency on the training maps"
    "$PM_IMIT" obsdiag maps="$TRAIN_LIST" tables="$TABLES" data_dir="$DATA" out_dir="$OUT/d1" \
      threads="$JOBS" 2> "$OUT/logs/d1.log"
  fi
  log "D1 done: $(tail -1 "$OUT/d1/obs_check.txt")"
fi

if has_stage pool1; then
  log "pool 1: D2 main arms and the 24-map DAgger run"
  J=$WORK/pool1.jobs; : > "$J"
  # Longest first.
  echo "dagger_job full24_shared $TRAIN_SET $REG/shared_ego-dist_s0/last.pt $FULL_ROUNDS $FULL_ROUND_EPOCHS $FULL_STARTS shared" >> "$J"
  for arm in wide s1 base200; do for head in shared joint; do echo "d2_job m4 $arm $head" >> "$J"; done; done
  for arm in wide s1 base200; do for head in shared joint; do echo "d2_job m1 $arm $head" >> "$J"; done; done
  for maps in m4 m1; do for head in shared joint; do echo "d2_job $maps base40 $head" >> "$J"; done; done
  run_pool "$J"
  log "pool 1 done"
fi

d2_eval_all() { # evaluates every finished D2 run and the registered 24-map models on the subsets
  local J=$WORK/eval.jobs; : > "$J"
  for dir in "$WORK"/d2/*/; do
    local name; name=$(basename "$dir")
    [ -f "$dir/train.txt" ] || continue
    echo "eval_job $name $dir/last.pt $(set_of "${name%%_*}") $OUT/d2/$name/last" >> "$J"
  done
  for head in shared joint; do
    [ -f "$REG/${head}_ego-dist_s0/last.pt" ] || continue
    for maps in m4 m1; do
      mkdir -p "$OUT/d2/${maps}_reg24_$head"
      echo "eval_job ${maps}_reg24_$head $REG/${head}_ego-dist_s0/last.pt $(set_of $maps) $OUT/d2/${maps}_reg24_$head/last" >> "$J"
    done
  done
  run_pool "$J"
}

if has_stage eval1; then
  log "eval 1: state metrics and benchmark episodes of the D2 runs"
  d2_eval_all
  python3 -I scripts/imitdiag_report.py best --out "$OUT"
  log "eval 1 done: best architecture $(cat "$OUT/BEST_ARCH")"
fi

if has_stage pool2; then
  [ -f "$OUT/BEST_ARCH" ] || { echo "run_imitdiag.sh: run eval1 first (OUT/BEST_ARCH)" >&2; exit 1; }
  BEST=$(cat "$OUT/BEST_ARCH")
  log "pool 2: D3 on the subset (base and $BEST) and the D2 arm s1w2"
  J=$WORK/pool2.jobs; : > "$J"
  for head in shared joint; do echo "d2_job m4 s1w2 $head" >> "$J"; done
  if [ "$BEST" != base ]; then
    for head in shared joint; do
      echo "dagger_job m4_${BEST}_$head $SUB4 $WORK/d2/m4_${BEST}_$head/last.pt $ROUNDS $ROUND_EPOCHS $STARTS $head $(arch_args "$BEST")" >> "$J"
    done
  fi
  for head in shared joint; do echo "d2_job m1 s1w2 $head" >> "$J"; done
  for head in shared joint; do
    echo "dagger_job m4_base_$head $SUB4 $WORK/d2/m4_base40_$head/last.pt $ROUNDS $ROUND_EPOCHS $STARTS $head" >> "$J"
  done
  run_pool "$J"
  log "pool 2 done"
fi

if has_stage eval2; then
  log "eval 2: remaining D2 runs; the 24-map DAgger models on training and validation maps"
  d2_eval_all
  F=$WORK/d3/full24_shared
  if [ -f "$F/dagger.txt" ]; then
    mkdir -p "$OUT/d3/full24_shared"
    J=$WORK/eval2.jobs; : > "$J"
    for r in 0 "$FULL_ROUNDS"; do
      P=$OUT/d3/full24_shared/round$r
      echo "[ -f $P.val.states.csv ] || { $PM_IMIT states model=$F/round_$r.pt name=full24@r$r split=val maps=$VAL_SET data_dir=$DATA out=$P.val.states.csv.tmp 2>> $OUT/logs/eval.log && mv $P.val.states.csv.tmp $P.val.states.csv; }" >> "$J"
      echo "[ -f $P.train.states.csv ] || { $PM_IMIT states model=$F/round_$r.pt name=full24@r$r split=train maps=$TRAIN_SET data_dir=$DATA out=$P.train.states.csv.tmp 2>> $OUT/logs/eval.log && mv $P.train.states.csv.tmp $P.train.states.csv; }" >> "$J"
      echo "[ -f $P.val.episodes.csv ] || { $PM_IMIT episodes set=$VAL_SET split=val policies=full24@r$r=imit:$F/round_$r.pt opponents=P5 tables=$TABLES limit=0 out=$P.val.episodes.csv.tmp 2>> $OUT/logs/eval.log && mv $P.val.episodes.csv.tmp $P.val.episodes.csv; }" >> "$J"
    done
    run_pool "$J"
  fi
  log "eval 2 done"
fi

if has_stage report; then
  python3 -I scripts/imitdiag_report.py tables --out "$OUT"
  log "report tables: $OUT/TABLES.md"
fi
log "run_imitdiag.sh finished in $(( ($(date +%s) - T0) / 60 )) min"
