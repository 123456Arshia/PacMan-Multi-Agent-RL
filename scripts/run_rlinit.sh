#!/usr/bin/env bash
# RL fine-tuning from the imitation model (results/rlinit/PROTOCOL.md).
# Run from the repository root. RESUMABLE: start the same command again after an interruption.
# A finished training run is skipped (its run.txt has a final status); a run that was in progress
# goes on from its last checkpoint (pm_train ckpt_every) and gives the same logs and snapshots as
# an uninterrupted run. A finished evaluation is skipped (its CSV exists). Every invocation is
# recorded in OUT/runner_invocations.txt; every run records its number of resumes (run.txt).
# Only one runner works on a WORK directory: a lock (WORK/.lock) is held by the runner and by
# every job it started. A runner that gets TERM / INT / HUP stops its jobs (every job, also a
# single training run, is waited for with the shell's wait, so the signal is handled at once).
# After kill -9 of the runner alone its jobs go on; wait for them or stop them
# (pkill -f "out_dir=WORK/") first.
#
#   scripts/run_rlinit.sh [--bin DIR] [--out DIR] [--work DIR] [--tables DIR] [--stages "..."]
#                         [--smoke]
#
#   --bin     directory holding pm_train and pm_imit                 (default build/imitdiag/src/app)
#   --out     results: CSVs, text files, TABLES.md (tracked)         (default results/rlinit)
#   --work    runs, snapshots, checkpoints, logs (WORK/logs)         (default runs/rlinit)
#   --tables  sim-table cache of the imitation experiment            (default runs/imit/tables,
#             else runs/imitdiag/tables_ro)
#   --stages  subset of: speed gate wave1 wave2 eval report          (default: all, in this order)
#   --smoke   tiny sizes (2 maps for the evaluations, which stand in for the validation maps
#             too: the validation maps are not read); refuses the registered --out / --work
#
# Stages (4 cores, every process 1 thread):
#   speed   4 short FT-TD runs side by side; the budget rule of the protocol fixes N (joint steps
#           with updates per arm) and the arms kept -> OUT/STAMP. Done once: an existing STAMP
#           is never rewritten.
#   gate    G0: the initialised and calibrated network (FT-TD seed 0 after its warm-up, no
#           update) must play every benchmark episode exactly as the imitation model. Also
#           evaluates the imitation model itself (the reference REF). Stops the run on a mismatch.
#   wave1   ft_td_s0, ft_mc_s0, ft_or_s0, scr_s0
#   wave2   ft_td_s1, ft_hi_s0, tandem_s0 (those kept by STAMP); on the 4th core: the diagnostic
#           td0, the frozen-body arms ft_orfz_s0 ft_tdfz_s0 ft_mcfz_s0, then evaluations of the
#           snapshots of wave 1 until the training runs of the wave end
#   eval    td0 and the frozen-body arms if they did not finish in wave 2 (side by side); the
#           remaining snapshots (4 at a
#           time), then ONE evaluation of every arm's last snapshot and of REF on the validation
#           maps
#   report  scripts/rlinit_report.py tables -> OUT/TABLES.md
#   extend  (not in the default list) the extension rule of the protocol: ft_mc_s1 and scr_s1,
#           their evaluation on the training maps (not on the validation maps), then the tables
#           again. The stage checks the rule itself (time left of the 12 h budget, counted from
#           the STAMP date) and refuses when it does not hold:
#           scripts/run_rlinit.sh --stages "extend report"
# Test maps are never read.
set -euo pipefail

BIN=build/imitdiag/src/app
OUT=results/rlinit
WORK=runs/rlinit
TABLES=
STAGES="speed gate wave1 wave2 eval report"
SMOKE=0
ARGS="$*"
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --tables) TABLES=$2; shift 2;;
    --stages) STAGES=$2; shift 2;;
    --smoke) SMOKE=1; shift;;
    *) echo "run_rlinit.sh: unknown argument $1" >&2; exit 2;;
  esac
done

# --- the pre-registered settings (results/rlinit/PROTOCOL.md) --------------------------------
TEMPLATE=configs/rlinit_template.cfg
JOBS=configs/rlinit_jobs.txt
MODEL=results/imitm1/models/wd_last.pt
REF_CSV=results/imitm1/final/wd.train.episodes.csv   # the imitation model's registered episodes
TRAIN_SET=maps/e3/imit_train_set.txt   # 24 training maps with their benchmark starts
VAL_SET=maps/e3/val_set.txt            # 6 validation maps (one final evaluation)
SNAPS="0 200 500 1000 2000 5000 10000 25000 50000 100000 150000 200000 250000 300000"
SPEED_WARMUP=2000; SPEED_STEPS=3000    # stage speed: update steps measured after the warm-up
TD0_STEPS=20000                        # diagnostic td0: steps with lr=0 after the warm-up
FZ_ARMS="ft_orfz_s0 ft_tdfz_s0 ft_mcfz_s0"   # frozen-body arms: the 4th core of wave 2
CKPT=10000                             # checkpoint about every CKPT joint steps
LIMIT=0                                # benchmark starts per map (0 = all 200)
SMOKE_WARMUP=                          # --smoke: warm-up of the fine-tune arms

if [ "$SMOKE" = 1 ]; then
  case "$OUT" in results/rlinit|results/rlinit/|./results/rlinit)
    echo "run_rlinit.sh: --smoke must not write to results/rlinit (pass --out)" >&2; exit 2;; esac
  case "$WORK" in runs/rlinit|runs/rlinit/|./runs/rlinit)
    echo "run_rlinit.sh: --smoke must not use runs/rlinit (pass --work)" >&2; exit 2;; esac
  SNAPS="0 200 400 1200"; SPEED_WARMUP=2500; SPEED_STEPS=600; TD0_STEPS=400; CKPT=300; LIMIT=10
  SMOKE_WARMUP=2500
fi
if [ -z "$TABLES" ]; then
  TABLES=runs/imit/tables
  [ -d "$TABLES" ] || TABLES=runs/imitdiag/tables_ro
fi
has_stage() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
PM_TRAIN=$BIN/pm_train; PM_IMIT=$BIN/pm_imit
[ -x "$PM_TRAIN" ] || { echo "run_rlinit.sh: $PM_TRAIN not found" >&2; exit 1; }
[ -x "$PM_IMIT" ] || { echo "run_rlinit.sh: $PM_IMIT not found" >&2; exit 1; }
[ -d "$TABLES" ] || { echo "run_rlinit.sh: sim-table directory $TABLES not found (--tables)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "run_rlinit.sh: $MODEL not found" >&2; exit 1; }
mkdir -p "$OUT/curve" "$OUT/val" "$WORK/logs" "$WORK/episodes"

# One runner per WORK directory. The jobs inherit the lock, so it is held while any of them lives.
exec 9> "$WORK/.lock"
if ! flock -n 9; then
  echo "run_rlinit.sh: $WORK is in use by another run_rlinit.sh or by jobs it left behind:" >&2
  pgrep -af "out_dir=$WORK/|out=$OUT/" >&2 || true
  echo "run_rlinit.sh: wait for them, or stop them, then start again" >&2
  exit 2
fi
if [ "$SMOKE" = 1 ]; then
  grep -v '^#' "$TRAIN_SET" | sed -n 1,2p > "$WORK/smoke_train_set.txt"
  grep -v '^#' "$TRAIN_SET" | sed -n 9,10p > "$WORK/smoke_val_set.txt"   # training maps as stand-ins
  TRAIN_SET=$WORK/smoke_train_set.txt; VAL_SET=$WORK/smoke_val_set.txt
  REF_CSV=-
fi
# Training never starts an episode from a benchmark start of the 24 training maps.
EXCLUDE=$(grep -v '^#' maps/e3/imit_train_set.txt | awk 'NF {print $2}' | paste -sd,)

log() { echo "[$(date -u +%H:%M:%S)] $*"; }
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) args: $ARGS" >> "$OUT/runner_invocations.txt"

stamp() { sed -n "s/^$1=//p" "$OUT/STAMP" | head -1; }
need_stamp() {
  [ -f "$OUT/STAMP" ] || { echo "run_rlinit.sh: $OUT/STAMP is missing (run the stage speed first)" >&2; exit 1; }
  N=$(stamp N); ARMS_KEPT=$(stamp arms)
  [ -n "$N" ] && [ "$N" -gt 0 ] ||
    { echo "run_rlinit.sh: STAMP has no budget (N=$N): the budget rule stopped the experiment" >&2; exit 1; }
}
kept() { case " $ARMS_KEPT " in *" $1 "*) return 0;; *) return 1;; esac; }
# The snapshot steps (after the warm-up) cut at N, always with N: "0,2000,...,N".
snap_list() {
  local s out=
  for s in $SNAPS; do if [ "$s" -lt "$N" ]; then out="$out$s,"; fi; done
  echo "$out$N"
}
# <arm> -> "<wave> <warm-up> <overrides...>" from the jobs file.
job_line() { awk -v a="$1" '$1 == a { $1 = ""; print; exit }' "$JOBS"; }
arm_warmup() {
  local w; w=$(job_line "$1" | awk '{print $2}')
  if [ -n "$SMOKE_WARMUP" ]; then   # --smoke: short warm-ups
    if [ "$w" -ge 40000 ]; then w=$SMOKE_WARMUP; else w=500; fi
  fi
  echo "$w"
}
finished() { grep -Eq '^status=(OK|FAILED_divergence)$' "$1/run.txt" 2>/dev/null; }
# Copies the small files of a run (also of one in progress) to OUT/<arm>/.
publish() {
  local arm=$1 f
  mkdir -p "$OUT/$arm"
  for f in run.txt train_log.csv td_log.csv calib.txt FAILED_divergence; do
    if [ -f "$WORK/$arm/$f" ]; then cp "$WORK/$arm/$f" "$OUT/$arm/"; fi
  done
}
# One pm_train run: <dir name> <warm-up> <steps after warm-up> <snap_at or -> <overrides...>.
# Skipped when finished; resumes from WORK/<name>/ckpt.pt when it exists. Exit status 3
# (FAILED_divergence) is a result, not an error.
train_run() {
  local name=$1 warm=$2 steps=$3 snaps=$4; shift 4
  local dir=$WORK/$name rc=0 logf=$WORK/logs/${name//\//_}.log
  local -a sets=()
  local kv
  for kv in "$@"; do sets+=(--set "${kv//@TABLES/$TABLES}"); done
  if [ "$snaps" != - ]; then sets+=(--set "snap_at=$snaps"); fi
  if ! finished "$dir"; then
    mkdir -p "$dir"
    echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) start or resume" >> "$logf"
    # In the background and waited for, so a signal to the runner is handled at once.
    "$PM_TRAIN" --config "$TEMPLATE" --quiet "${sets[@]}" --set "warmup=$warm" \
      --set "steps=$((warm + steps))" --set "ckpt_every=$CKPT" --set "exclude_starts=$EXCLUDE" \
      --set "out_dir=$dir" >> "$logf" 2>&1 &
    wait $! || rc=$?
    if [ "$rc" != 0 ] && [ "$rc" != 3 ]; then return "$rc"; fi
  fi
  publish "$name"
}
# <arm>: the training run of an arm of the jobs file.
arm_job() {
  local arm=$1 line
  line=$(job_line "$arm")
  [ -n "$line" ] || { echo "run_rlinit.sh: arm $arm is not in $JOBS" >&2; return 1; }
  # shellcheck disable=SC2086
  set -- $line
  shift 2
  train_run "$arm" "$(arm_warmup "$arm")" "$N" "$(snap_list)" "$@"
}
# The diagnostic td0: FT-TD seed 0 with lr=0 for TD0_STEPS steps after the warm-up.
td0_job() {
  # shellcheck disable=SC2046
  set -- $(job_line ft_td_s0); shift 2
  train_run td0 "$(arm_warmup ft_td_s0)" "$TD0_STEPS" - "$@" lr=0
}
# One evaluation: <label> <policy spec> <set> <split> <out prefix> [episodes dir]. Skipped when
# its CSV exists. With an episodes dir also <prefix>.summary.csv (per map: episodes identical to
# REF, mean gamma^(T-1)).
eval_cmd() {
  local label=$1 spec=$2 set=$3 split=$4 prefix=$5 edir=${6:-}
  local cmd="[ -f $prefix.episodes.csv ] || { $PM_IMIT episodes set=$set split=$split policies=$label=$spec opponents=P5 tables=$TABLES limit=$LIMIT threads=1"
  if [ -n "$edir" ]; then cmd="$cmd episodes_dir=$edir"; fi
  cmd="$cmd out=$prefix.episodes.csv.tmp 2>> $WORK/logs/eval.log"
  if [ -n "$edir" ]; then
    cmd="$cmd && python3 -I scripts/rlinit_report.py episodes --dir $edir --ref $WORK/episodes/ref.0 --label $label --ref-label ref --out $prefix.summary.csv"
  fi
  echo "$cmd && mv $prefix.episodes.csv.tmp $prefix.episodes.csv; }"
}
# Evaluation commands of every snapshot of the given arms on the training maps (the curve).
curve_jobs() {
  local arm snap j x warm
  for arm in "$@"; do
    warm=$(arm_warmup "$arm")
    for snap in "$WORK/$arm"/snap_[0-9]*.pt; do
      [ -f "$snap" ] || continue
      j=${snap##*/snap_}; j=${j%.pt}; x=$((j - warm))
      eval_cmd "$arm" "imit:$snap" "$TRAIN_SET" train "$OUT/curve/$arm.$x" "$WORK/episodes/$arm.$x"
    done
  done
}
run_jobs_file() {   # <file> <parallel>
  xargs -r -P "$2" -I{} bash -c '{}' < "$1" &
  wait $! || { echo "run_rlinit.sh: an evaluation job failed (see $WORK/logs/eval.log); start again to resume" >&2; return 1; }
}

# Runs the given commands at the same time. If one fails, every process of this WORK directory
# is stopped and the script ends with status 1 (start it again to resume).
# Waits only for its own jobs (another background job of the runner, such as the side slot of
# wave 2, does not count).
run_together() {
  local cmd rc=0 done_pid st i
  local -a pids=()
  for cmd in "$@"; do
    # shellcheck disable=SC2086
    ( $cmd ) &
    pids+=($!)
  done
  while [ "${#pids[@]}" -gt 0 ]; do
    st=0
    wait -n -p done_pid "${pids[@]}" || st=$?
    if [ "$st" != 0 ]; then rc=1; break; fi
    for i in "${!pids[@]}"; do
      if [ "${pids[$i]}" = "$done_pid" ]; then unset "pids[$i]"; fi
    done
    pids=("${pids[@]}")
  done
  if [ "$rc" != 0 ]; then
    pkill -f "out_dir=$WORK/" 2>/dev/null || true
    pkill -f "out=$OUT/" 2>/dev/null || true
    wait || true
    echo "run_rlinit.sh: a job failed (see $WORK/logs); start the script again to resume" >&2
    exit 1
  fi
}

# A stopped runner (TERM, INT, HUP) stops its jobs, so nothing goes on unseen.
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
  pkill -f "out=$OUT/" 2>/dev/null || true
  echo "run_rlinit.sh: stopped by a signal; its jobs were stopped. Start it again to resume" >&2
  exit 143
}
trap stop_all TERM INT HUP

T0=$(date +%s)

if has_stage speed; then
  if [ -f "$OUT/STAMP" ]; then
    log "speed: $OUT/STAMP exists (N=$(stamp N)); not measured again"
  else
    log "speed: 4 FT-TD runs side by side ($SPEED_STEPS update steps after a warm-up of $SPEED_WARMUP)"
    speed_run() { train_run "speed/p$1" "$SPEED_WARMUP" "$SPEED_STEPS" - "seed=$1"; }
    run_together "speed_run 0" "speed_run 1" "speed_run 2" "speed_run 3"
    SMOKE_FLAG=; if [ "$SMOKE" = 1 ]; then SMOKE_FLAG=--smoke; fi
    # Provenance: the commit, whether the tree had changes, and the hashes of the files the run
    # depends on (the binaries, the configs, the scripts, the protocol, the start model).
    GIT_HEAD=$(git rev-parse HEAD 2>/dev/null || echo unknown)
    GIT_DIRTY=$(git status --porcelain 2>/dev/null | wc -l)
    # shellcheck disable=SC2086
    python3 -I scripts/rlinit_report.py budget --out "$OUT" --jobs "$JOBS" $SMOKE_FLAG \
      --git-head "$GIT_HEAD" --git-dirty "$GIT_DIRTY" \
      --hash "$PM_TRAIN" "$PM_IMIT" "$TEMPLATE" "$JOBS" scripts/run_rlinit.sh \
      scripts/rlinit_report.py "$MODEL" -- \
      "$WORK"/speed/p0/run.txt "$WORK"/speed/p1/run.txt "$WORK"/speed/p2/run.txt "$WORK"/speed/p3/run.txt
    log "speed: $(grep -E '^(speed_min|N|arms)=' "$OUT/STAMP" | paste -sd' ')"
  fi
fi

if has_stage gate; then
  need_stamp
  if grep -q '^gate=pass' "$OUT/GATE.txt" 2>/dev/null; then
    log "gate: passed before ($OUT/GATE.txt)"
  else
    log "gate: warm-up and calibration of FT-TD seed 0, then the benchmark episodes of the start network and of the imitation model"
    # The run of FT-TD seed 0 cut at the end of its warm-up: the same warm-up and calibration.
    # shellcheck disable=SC2046
    set -- $(job_line ft_td_s0); shift 2
    train_run gate "$(arm_warmup ft_td_s0)" 0 0 "$@"
    cp "$WORK/gate/calib.txt" "$OUT/gate_calib.txt"
    J=$WORK/gate.jobs
    {
      # REF first (its summary compares it with itself), then the start network.
      eval_cmd ref "imit:$MODEL" "$TRAIN_SET" train "$OUT/curve/ref.0" "$WORK/episodes/ref.0"
    } > "$J"
    run_jobs_file "$J" 1
    eval_cmd init "imit:$WORK/gate/snap_init.pt" "$TRAIN_SET" train "$OUT/curve/init.0" "$WORK/episodes/init.0" > "$J"
    run_jobs_file "$J" 1
    python3 -I scripts/rlinit_report.py gate --out "$OUT" --registered "$REF_CSV" ||
      { echo "run_rlinit.sh: gate G0 FAILED (see $OUT/GATE.txt): the start network does not play as the imitation model. This is a bug; nothing else is run" >&2; exit 1; }
    log "gate: $(grep '^gate=' "$OUT/GATE.txt")"
  fi
fi

if has_stage wave1; then
  need_stamp
  grep -q '^gate=pass' "$OUT/GATE.txt" 2>/dev/null ||
    { echo "run_rlinit.sh: wave1 needs a passed gate (run the stage gate)" >&2; exit 1; }
  log "wave1: ft_td_s0 ft_mc_s0 ft_or_s0 scr_s0, N=$N update steps each"
  run_together "arm_job ft_td_s0" "arm_job ft_mc_s0" "arm_job ft_or_s0" "arm_job scr_s0"
  log "wave1 done"
fi

if has_stage wave2; then
  need_stamp
  grep -q '^gate=pass' "$OUT/GATE.txt" 2>/dev/null ||
    { echo "run_rlinit.sh: wave2 needs a passed gate (run the stage gate)" >&2; exit 1; }
  W2=()
  for arm in ft_td_s1 ft_hi_s0 tandem_s0; do
    if kept "$arm"; then W2+=("arm_job $arm"); fi
  done
  # The 4th core: a chain of the TD-error diagnostic (FT-TD seed 0 with lr=0) and the frozen-body
  # arms (FZ_ARMS, one after the other). When the 3 training runs of the wave end, the snapshots
  # of every finished arm are evaluated on those 3 cores while the chain goes on. The runner
  # then waits for the chain. What is left is done by the stage eval (which also finishes the
  # chain's runs if they were stopped).
  fz_chain() {
    local a
    td0_job
    for a in $FZ_ARMS; do if kept "$a"; then arm_job "$a"; fi; done
  }
  log "wave2: ${W2[*]} + on the 4th core: td0 $FZ_ARMS"
  fz_chain & CHAIN=$!
  run_together "${W2[@]}"
  log "wave2: training runs done; evaluations (3 at a time) while the chain goes on"
  # shellcheck disable=SC2046
  curve_jobs ft_td_s0 ft_mc_s0 ft_or_s0 scr_s0 $(for a in ft_td_s1 ft_hi_s0 tandem_s0; do
    if kept "$a"; then echo "$a"; fi; done) > "$WORK/curve2.jobs"
  if ! run_jobs_file "$WORK/curve2.jobs" 3; then
    # shellcheck disable=SC2046
    kill $(descendants "$CHAIN") "$CHAIN" 2>/dev/null || true
    pkill -f "out_dir=$WORK/" 2>/dev/null || true
    wait || true
    exit 1
  fi
  if ! wait "$CHAIN"; then
    echo "run_rlinit.sh: td0 or a frozen-body run failed (see $WORK/logs); start again to resume" >&2
    exit 1
  fi
  log "wave2 done"
fi

if has_stage eval; then
  need_stamp
  # Skipped when finished (wave 2 normally ran them).
  SIDE_JOBS=("td0_job")
  for arm in $FZ_ARMS; do if kept "$arm"; then SIDE_JOBS+=("arm_job $arm"); fi; done
  run_together "${SIDE_JOBS[@]}"
  log "eval: remaining snapshots on the training maps"
  ARMS_DONE=()
  for arm in $ARMS_KEPT; do
    finished "$WORK/$arm" ||
      { echo "run_rlinit.sh: eval: $arm is not finished (run the stages wave1 wave2)" >&2; exit 1; }
    ARMS_DONE+=("$arm")
  done
  curve_jobs "${ARMS_DONE[@]}" > "$WORK/curve.jobs"
  run_jobs_file "$WORK/curve.jobs" 4
  log "eval: validation maps, once (the last snapshot of every arm, and the imitation model)"
  J=$WORK/val.jobs
  eval_cmd ref "imit:$MODEL" "$VAL_SET" val "$OUT/val/ref" > "$J"
  for arm in "${ARMS_DONE[@]}"; do
    # The last snapshot: the largest joint step (also for a run that stopped early).
    last=$(ls "$WORK/$arm"/snap_[0-9]*.pt | sed 's/.*snap_\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
    eval_cmd "$arm" "imit:$WORK/$arm/snap_$last.pt" "$VAL_SET" val "$OUT/val/$arm" >> "$J"
  done
  run_jobs_file "$J" 4
  log "eval done"
fi

if has_stage extend; then
  need_stamp
  [ -f "$OUT/val/ref.episodes.csv" ] ||
    { echo "run_rlinit.sh: extend comes after the stage eval" >&2; exit 1; }
  # The extension rule (time left of the budget); once allowed, a resume does not check again.
  if [ ! -f "$OUT/EXTENSION.txt" ]; then
    python3 -I scripts/rlinit_report.py extend-check --out "$OUT" ||
      { echo "run_rlinit.sh: the extension rule does not allow the extension (see above)" >&2; exit 1; }
  fi
  log "extend: ft_mc_s1 scr_s1 (extension rule), N=$N update steps each"
  run_together "arm_job ft_mc_s1" "arm_job scr_s1"
  curve_jobs ft_mc_s1 scr_s1 > "$WORK/curve_ext.jobs"
  run_jobs_file "$WORK/curve_ext.jobs" 4
  log "extend done"
fi

if has_stage report; then
  need_stamp
  for arm in $ARMS_KEPT td0 $(sed -n 's/^extension=//p' "$OUT/EXTENSION.txt" 2>/dev/null); do publish "$arm"; done
  ( cd "$WORK" && sha256sum */snap_[0-9]*.pt gate/snap_init.pt 2>/dev/null ) > "$OUT/SHA256SUMS" || true
  python3 -I scripts/rlinit_report.py tables --out "$OUT" --jobs "$JOBS"
  log "report tables: $OUT/TABLES.md"
fi
log "run_rlinit.sh finished in $(( ($(date +%s) - T0) / 60 )) min (this invocation)"
