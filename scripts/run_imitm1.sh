#!/usr/bin/env bash
# Experiment M1: near-oracle imitation on the 24 training maps (results/imitm1/PROTOCOL.md).
# Run from the repository root. RESUMABLE: start the same command again after an interruption.
# A finished job is skipped (its train.txt / dagger.txt exists); a job that was in progress goes
# on after its last finished epoch (pm_imit resume=1) and gives the same files as an uninterrupted
# run, but the wall-clock columns. Every invocation is recorded in OUT/runner_invocations.txt and
# every job records its number of resumes (resumes=N in train.txt / dagger.txt).
# Only one runner works on a WORK directory: a lock (WORK/.lock) is held by the runner and by
# every job it started, so a second start is refused while any of them is alive. A runner that
# gets TERM / INT / HUP stops its jobs. After kill -9 of the runner alone its jobs go on and
# finish their chain; wait for them or stop them (pkill -f "out_dir=WORK/") before a new start.
#
#   scripts/run_imitm1.sh [--bin DIR] [--out DIR] [--work DIR] [--tables DIR] [--data DIR]
#                         [--stages "..."] [--extend] [--smoke]
#
#   --bin     directory holding pm_imit                              (default build/imitdiag/src/app)
#   --out     results: CSVs, text files and TABLES.md (committed)    (default results/imitm1)
#   --work    models, checkpoints, logs (WORK/logs); never committed (default runs/imitm1)
#   --tables  sim-table cache of the imitation experiment            (default runs/imit/tables)
#   --data    labelled state sets of the imitation experiment        (default runs/imit/data)
#   --stages  subset of: train decide eval report                    (default: all, in this order)
#   --extend  the pre-registered extension: the wide DAgger run and its control go on to
#             EXT_ROUNDS rounds (allowed only when OUT/EXTENSION.txt says extend=yes). The first
#             such start writes extension_run=yes to EXTENSION.txt; from then on every start
#             needs --extend (so "the same command again" also resumes an extended run, in every
#             stage), and a start without it is refused.
#   --smoke   tiny sizes on 2 training maps (2 others stand in for the validation maps, which
#             are not read); refuses the registered --out / --work
#
# Arms (WORK/<arm>/, results copied to OUT/<arm>/):
#   w0    wide network (channels x4, FC 256), per-ghost head, 24 maps, 60 epochs
#   b200  existing network (88k parameters), 24 maps, 200 epochs
#   wd    DAgger from w0                      wc   control of wd: its gradient steps, original states only
#   bd    DAgger from b200                    bc   control of bd
# Stages and cores (4 cores):
#   train   two chains at the same time:
#             wide chain:     w0 (3 threads), then wd and wc together (2 threads each)
#             existing chain: b200, then bd, then bc (1 thread each, one after the other)
#           wc waits for wd's collection of each round, then trains. While wd and wc run next
#           to the existing chain there are 5 threads on 4 cores; measured, this does not slow
#           the wide jobs.
#   decide  the fixed extension rule on wd's training-map benchmark -> OUT/EXTENSION.txt.
#           If it says extend=yes the script stops here; start it again with --extend (or with
#           --stages "eval report" to end without the extension).
#   eval    ONE final evaluation of every arm's last model: state metrics and all benchmark
#           starts vs P5, on the training maps and on the VALIDATION maps (4 jobs, 1 thread each).
#           Refused unless every arm is finished with the rounds of this run (wd and wc both
#           at ROUNDS, or both at EXT_ROUNDS after the extension).
#   report  scripts/imitm1_report.py -> OUT/TABLES.md
# Test maps are never read. A resumed job must keep its thread count (the checkpoint refuses
# another config), so do not edit the thread numbers between invocations.
set -euo pipefail

BIN=build/imitdiag/src/app
OUT=results/imitm1
WORK=runs/imitm1
TABLES=runs/imit/tables
DATA=runs/imit/data
STAGES="train decide eval report"
SMOKE=0
EXTEND=0
ARGS="$*"
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --tables) TABLES=$2; shift 2;;
    --data) DATA=$2; shift 2;;
    --stages) STAGES=$2; shift 2;;
    --extend) EXTEND=1; shift;;
    --smoke) SMOKE=1; shift;;
    *) echo "run_imitm1.sh: unknown argument $1" >&2; exit 2;;
  esac
done

# --- the pre-registered settings (results/imitm1/PROTOCOL.md) --------------------------------
OBS=ego+dist
HEAD=shared
SEED=0
TRAIN_SET=maps/e3/imit_train_set.txt   # 24 training maps with their benchmark starts
VAL_SET=maps/e3/val_set.txt            # 6 validation maps
WIDE="width=4 fc=256"
E_W0=60; E_B200=200                    # epochs of the base trainings
ROUNDS=6; EXT_ROUNDS=9                 # DAgger rounds; with --extend (wide arms only)
ROUND_EPOCHS=8; STARTS=50              # epochs per round; fresh starts per map and round
BENCH_LIMIT=100                        # benchmark starts per map after each round
FINAL_LIMIT=0                          # final evaluation: all benchmark starts
T_W0=3; T_WD=2; T_B=1                  # threads: w0; wd and wc; b200, bd and bc
CONTROL_WAIT=43200                     # seconds a control waits for its DAgger run's next round

if [ "$SMOKE" = 1 ]; then
  case "$OUT" in results/imitm1|results/imitm1/|./results/imitm1)
    echo "run_imitm1.sh: --smoke must not write to results/imitm1 (pass --out)" >&2; exit 2;; esac
  case "$WORK" in runs/imitm1|runs/imitm1/|./runs/imitm1)
    echo "run_imitm1.sh: --smoke must not use runs/imitm1 (pass --work)" >&2; exit 2;; esac
  SUB4=results/imitdiag/lists/sub4_set.txt
  TRAIN_SET=$WORK/smoke_train_set.txt; VAL_SET=$WORK/smoke_val_set.txt
  E_W0=3; E_B200=4; ROUNDS=2; EXT_ROUNDS=3; ROUND_EPOCHS=2; STARTS=5; BENCH_LIMIT=10; FINAL_LIMIT=10
fi
WIDE_ROUNDS=$ROUNDS
has_stage() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
PM_IMIT=$BIN/pm_imit
[ -x "$PM_IMIT" ] || { echo "run_imitm1.sh: $PM_IMIT not found" >&2; exit 1; }
mkdir -p "$OUT/final" "$WORK/logs"

# One runner per WORK directory. The jobs inherit the lock, so it is held while any of them lives.
exec 9> "$WORK/.lock"
if ! flock -n 9; then
  echo "run_imitm1.sh: $WORK is in use by another run_imitm1.sh or by jobs it left behind:" >&2
  pgrep -af "out_dir=$WORK/|out=$OUT/final/" >&2 || true
  echo "run_imitm1.sh: wait for them, or stop them, then start again" >&2
  exit 2
fi
if [ "$SMOKE" = 1 ]; then
  grep -v '^#' "$SUB4" | sed -n 1,2p > "$WORK/smoke_train_set.txt"
  grep -v '^#' "$SUB4" | sed -n 3,4p > "$WORK/smoke_val_set.txt"   # training maps as stand-ins
fi

# The extension. extension_run=yes in EXTENSION.txt means: the extension was started. From
# then on the wide arms belong to an EXT_ROUNDS run and every start must say --extend.
EXT_STARTED=0
if grep -q '^extension_run=' "$OUT/EXTENSION.txt" 2>/dev/null; then EXT_STARTED=1; fi
if [ "$EXTEND" = 1 ]; then
  grep -q '^extend=yes' "$OUT/EXTENSION.txt" 2>/dev/null ||
    { echo "run_imitm1.sh: --extend needs OUT/EXTENSION.txt with extend=yes (stage decide)" >&2; exit 2; }
  if [ "$EXT_STARTED" = 0 ]; then
    # The first start of the extension. Not after a final evaluation without it.
    if ls "$OUT"/final/* >/dev/null 2>&1; then
      echo "run_imitm1.sh: --extend after the final evaluation is not allowed (OUT/final has files)" >&2; exit 2
    fi
    has_stage train ||
      { echo "run_imitm1.sh: the first --extend start needs the stage train" >&2; exit 2; }
    echo "extension_run=yes rounds=$EXT_ROUNDS" >> "$OUT/EXTENSION.txt"
  fi
  WIDE_ROUNDS=$EXT_ROUNDS
elif [ "$EXT_STARTED" = 1 ] && { has_stage train || has_stage decide || has_stage eval; }; then
  echo "run_imitm1.sh: the extension was started (extension_run in $OUT/EXTENSION.txt)." >&2
  echo "run_imitm1.sh: start again with --extend (the same paths and stages)" >&2
  exit 2
fi

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) args: $ARGS" >> "$OUT/runner_invocations.txt"

# Copies the small result files of an arm (also of a run in progress) to OUT/<arm>/.
publish() {
  local arm=$1 f
  mkdir -p "$OUT/$arm"
  for f in train_log.csv train.txt dagger_log.csv dagger_bench.csv dagger.txt; do
    if [ -f "$WORK/$arm/$f" ]; then cp "$WORK/$arm/$f" "$OUT/$arm/"; fi
  done
}

# A base training: <arm> <threads> <epochs> <lr_final> [net keys...]. Resumable.
train_job() {
  local arm=$1 threads=$2 epochs=$3 lr_final=$4; shift 4
  local dir=$WORK/$arm
  if [ ! -f "$dir/train.txt" ]; then
    mkdir -p "$dir"
    echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) start or resume" >> "$WORK/logs/$arm.log"
    "$PM_IMIT" train head="$HEAD" obs="$OBS" seed="$SEED" threads="$threads" lr=1e-3 \
      lr_final="$lr_final" epochs="$epochs" eval_every=5 resume=1 train_maps="$TRAIN_SET" \
      val_maps="$VAL_SET" data_dir="$DATA" out_dir="$dir" "$@" >> "$WORK/logs/$arm.log" 2>&1
  fi
  publish "$arm"
}
# A DAgger run or its control: <arm> <threads> <init arm> <rounds> <reference arm or ->
# [net keys...]. Resumable; a finished run with fewer rounds is continued (the extension).
dagger_job() {
  local arm=$1 threads=$2 init=$3 rounds=$4 ref=$5; shift 5
  local dir=$WORK/$arm
  local -a extra=()
  if [ "$ref" != - ]; then extra=(control_of="$WORK/$ref" control_wait="$CONTROL_WAIT"); fi
  local have=
  if [ -f "$dir/dagger.txt" ]; then have=$(sed -n 's/^rounds=//p' "$dir/dagger.txt" | head -1); fi
  if [ -n "$have" ] && [ "$have" -gt "$rounds" ]; then
    echo "run_imitm1.sh: $arm is finished with $have rounds, more than the $rounds asked for" >&2
    return 1
  fi
  if [ "$have" != "$rounds" ]; then
    mkdir -p "$dir"
    echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) start or resume, rounds=$rounds" >> "$WORK/logs/$arm.log"
    "$PM_IMIT" dagger head="$HEAD" obs="$OBS" seed="$SEED" threads="$threads" \
      train_set="$TRAIN_SET" data_dir="$DATA" tables="$TABLES" out_dir="$dir" \
      init="$WORK/$init/last.pt" rounds="$rounds" round_epochs="$ROUND_EPOCHS" round_lr=5e-4 \
      round_lr_final=1e-4 starts_per_round="$STARTS" eval_limit="$BENCH_LIMIT" resume=1 \
      exclude_heldout=1 "${extra[@]}" "$@" >> "$WORK/logs/$arm.log" 2>&1
  fi
  publish "$arm"
}

# Runs the given commands at the same time. If one fails, every pm_imit process of this WORK
# directory is stopped and the script ends with status 1 (start it again to resume).
run_together() {
  local cmd n=0 rc=0
  for cmd in "$@"; do
    # shellcheck disable=SC2086
    ( $cmd ) &
    n=$((n + 1))
  done
  # wait -n: the first job that fails is seen at once, whichever it is.
  while [ "$n" -gt 0 ]; do
    if ! wait -n; then rc=1; break; fi
    n=$((n - 1))
  done
  if [ "$rc" != 0 ]; then
    pkill -f "out_dir=$WORK/" 2>/dev/null || true
    wait || true
    echo "run_imitm1.sh: a job failed (see $WORK/logs); start the script again to resume" >&2
    exit 1
  fi
}
# shellcheck disable=SC2086
chain_wide() {
  train_job w0 $T_W0 $E_W0 1e-4 $WIDE
  run_together "dagger_job wd $T_WD w0 $WIDE_ROUNDS - $WIDE" "dagger_job wc $T_WD w0 $WIDE_ROUNDS wd $WIDE"
}
chain_existing() {
  train_job b200 $T_B $E_B200 3e-4
  dagger_job bd $T_B b200 $ROUNDS -
  dagger_job bc $T_B b200 $ROUNDS bd
}

# A stopped runner (TERM, INT, HUP) stops its chains and jobs, so nothing goes on unseen.
descendants() {
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done
}
stop_all() {
  trap - TERM INT HUP
  local list
  list=$(descendants $$)
  # shellcheck disable=SC2086
  [ -z "$list" ] || kill $list 2>/dev/null || true
  pkill -f "out_dir=$WORK/" 2>/dev/null || true
  pkill -f "out=$OUT/final/" 2>/dev/null || true
  echo "run_imitm1.sh: stopped by a signal; its jobs were stopped. Start it again to resume" >&2
  exit 143
}
trap stop_all TERM INT HUP

T0=$(date +%s)

if has_stage train; then
  log "train: wide chain (w0: $E_W0 epochs; wd, wc: $WIDE_ROUNDS rounds) and existing chain (b200: $E_B200 epochs; bd, bc: $ROUNDS rounds)"
  run_together chain_wide chain_existing
  log "train done"
fi

if has_stage decide; then
  for arm in w0 b200 wd wc bd bc; do publish "$arm"; done
  if [ ! -f "$OUT/EXTENSION.txt" ]; then
    python3 -I scripts/imitm1_report.py decide --out "$OUT"
  fi
  log "decide: $(grep '^extend=' "$OUT/EXTENSION.txt")"
  if [ "$EXTEND" = 0 ] && grep -q '^extend=yes' "$OUT/EXTENSION.txt" && has_stage eval; then
    python3 -I scripts/imitm1_report.py tables --out "$OUT"
    log "the extension rule applies: stopping before the final evaluation."
    log "go on with:  scripts/run_imitm1.sh <same paths> --extend"
    log "or end without the extension:  scripts/run_imitm1.sh <same paths> --stages \"eval report\""
    exit 0
  fi
fi

if has_stage eval; then
  log "eval: final models on the training and the validation maps"
  # The extension question must be settled, and every arm finished with the rounds of this
  # run: wd and wc are compared at the same round, never one extended and the other not.
  [ -f "$OUT/EXTENSION.txt" ] ||
    { echo "run_imitm1.sh: eval needs $OUT/EXTENSION.txt (run the stage decide first)" >&2; exit 1; }
  for arm in w0 b200; do
    [ -f "$WORK/$arm/train.txt" ] ||
      { echo "run_imitm1.sh: eval: $arm is not finished (run the stage train)" >&2; exit 1; }
  done
  for arm in wd wc bd bc; do
    case $arm in wd|wc) R=$WIDE_ROUNDS;; *) R=$ROUNDS;; esac
    grep -q "^rounds=$R\$" "$WORK/$arm/dagger.txt" 2>/dev/null ||
      { echo "run_imitm1.sh: eval: $arm is not finished with $R rounds (run the stage train)" >&2; exit 1; }
  done
  J=$WORK/eval.jobs; : > "$J"
  for arm in w0 b200 wd wc bd bc; do
    M=$WORK/$arm/last.pt
    [ -f "$M" ] || { echo "run_imitm1.sh: $M missing" >&2; exit 1; }
    for split in train val; do
      if [ "$split" = train ]; then SET=$TRAIN_SET; else SET=$VAL_SET; fi
      P=$OUT/final/$arm.$split
      # Episodes first (the long jobs).
      echo "[ -f $P.episodes.csv ] || { $PM_IMIT episodes set=$SET split=$split policies=$arm=imit:$M opponents=P5 tables=$TABLES limit=$FINAL_LIMIT threads=1 out=$P.episodes.csv.tmp 2>> $WORK/logs/eval.log && mv $P.episodes.csv.tmp $P.episodes.csv; }" >> "$J"
    done
  done
  for arm in w0 b200 wd wc bd bc; do
    M=$WORK/$arm/last.pt
    for split in train val; do
      if [ "$split" = train ]; then SET=$TRAIN_SET; else SET=$VAL_SET; fi
      P=$OUT/final/$arm.$split
      echo "[ -f $P.states.csv ] || { $PM_IMIT states model=$M name=$arm split=$split maps=$SET data_dir=$DATA threads=1 out=$P.states.csv.tmp 2>> $WORK/logs/eval.log && mv $P.states.csv.tmp $P.states.csv; }" >> "$J"
    done
  done
  # In the background, so that a signal to the runner is handled at once (trap stop_all).
  xargs -r -P 4 -I{} bash -c '{}' < "$J" &
  wait $! || { echo "run_imitm1.sh: an evaluation job failed (see $WORK/logs/eval.log); start again to resume" >&2; exit 1; }
  log "eval done"
fi

if has_stage report; then
  for arm in w0 b200 wd wc bd bc; do publish "$arm"; done
  python3 -I scripts/imitm1_report.py tables --out "$OUT"
  log "report tables: $OUT/TABLES.md"
fi
log "run_imitm1.sh finished in $(( ($(date +%s) - T0) / 60 )) min (this invocation)"
