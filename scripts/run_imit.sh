#!/usr/bin/env bash
# Oracle-imitation experiment runner (results/imit/PROTOCOL.md). Resumable: every step is skipped
# when its output exists, and re-running a finished stage is a no-op. Run from the repository root.
# The sizes of a run are written to WORK/STAMP and OUT/STAMP; a directory that was filled with
# other sizes (e.g. by a smoke run) is refused instead of being silently reused.
#
#   scripts/run_imit.sh [--bin DIR] [--out DIR] [--work DIR] [--jobs P] [--threads T]
#                       [--stages "oracle starts data train val report"] [--smoke]
#                       [--set NAME=VALUE]...
#
#   --bin      directory holding pm_oracle, pm_imit, pm_starts   (default build/imit/src/app)
#   --out      committed results: CSVs, ORACLE.md, REPORT.md     (default results/imit)
#   --work     tables cache, state sets, model directories       (default runs/imit; never committed)
#   --jobs     training / evaluation processes run at a time     (default 4)
#   --threads  threads per training process                      (default 1)
#   --stages   subset of: oracle starts data train val test report
#              default: "oracle starts data train val report". The TEST stage is never run by
#              default: it is run once, explicitly, after the validation report is final
#              (--stages "test report"), and refuses to run twice (OUT/TEST_DONE).
#   --set      override one of the pre-registered sizes below (HEADS, OBS, SEEDS, EPOCHS,
#              TRAIN_TRAJ, TRAIN_UNIF, EVAL_TRAJ, EVAL_UNIF, LIMIT); only with --smoke, so that a
#              registered run cannot silently deviate from the protocol.
#   --smoke    pipeline check: 3 training maps, 2 validation maps, 2 test maps, small state sets,
#              2 epochs, 2 models, 20 starts per map. Refuses --out results/imit and
#              --work runs/imit (the registered run's directories): pass both explicitly.
#
# Stages
#   oracle  T_all / T_p5 tables and statistics of all 48 maps -> OUT/oracle/<map>.tsv, ORACLE.md,
#           oracle_stats.csv, LABELS (the pre-registered label choice from train + val maps only)
#   starts  protocol-R start files of the 24 training maps (maps/e3/starts/<map>_imit_train.txt,
#           stream startset-imit-train-<map>, 200 starts) and maps/e3/imit_train_set.txt
#   data    labelled state sets of the training and validation maps, oracle reference rollouts
#   train   the run matrix head x obs x seed
#   val     state metrics and full episodes on training and validation maps, for both checkpoints
#           of every run: best.pt (validation-selected epoch) and last.pt (final epoch)
#   test    (once) state sets, state metrics and episodes on the 18 test maps
#   report  OUT/REPORT.md
set -euo pipefail

BIN=build/imit/src/app
OUT=results/imit
WORK=runs/imit
JOBS=4
THREADS=1
STAGES="oracle starts data train val report"
SMOKE=0
SETS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --work) WORK=$2; shift 2;;
    --jobs) JOBS=$2; shift 2;;
    --threads) THREADS=$2; shift 2;;
    --stages) STAGES=$2; shift 2;;
    --smoke) SMOKE=1; shift;;
    --set) SETS+=("$2"); shift 2;;
    *) echo "run_imit.sh: unknown argument $1" >&2; exit 2;;
  esac
done

# --- the pre-registered sizes (results/imit/PROTOCOL.md) ------------------------------------
HEADS="shared joint"
OBS="plain ego ego+dist"
SEEDS="0 1"
EPOCHS=40
TRAIN_TRAJ=8000; TRAIN_UNIF=8000      # per training map; 10% held out
EVAL_TRAJ=2000;  EVAL_UNIF=2000       # per validation / test map (all held out)
LIMIT=0                               # starts per map in episodes (0 = all)
OPPONENTS=P5,P3,P1
DATA_SEED=0
TRAIN_LIST=maps/e3/train_maps.txt
VAL_SET=maps/e3/val_set.txt
TEST_SET=maps/e3/test_set.txt
TRAIN_SET=maps/e3/imit_train_set.txt
# Optional reference row "rl_pilot": an RL snapshot (pm-snapshot-v1), e.g.
#   RL_SNAPSHOT=/path/to/runs/e3b/sight_coef_vdn_s0/snap_400000.pt scripts/run_imit.sh ...
# Used only if set and the file exists.
RL_SNAPSHOT=${RL_SNAPSHOT:-}

if [ "$SMOKE" = 1 ]; then
  case "$OUT" in results/imit|results/imit/|./results/imit|./results/imit/)
    echo "run_imit.sh: --smoke must not write to results/imit (pass --out)" >&2; exit 2;; esac
  case "$WORK" in runs/imit|runs/imit/|./runs/imit|./runs/imit/)
    echo "run_imit.sh: --smoke must not use the registered work dir runs/imit (pass --work)" >&2; exit 2;; esac
fi
mkdir -p "$OUT" "$WORK"/{tables,data,oracle,lists,models,logs}

if [ "$SMOKE" = 1 ]; then
  HEADS="shared joint"; OBS="ego"; SEEDS="0"; EPOCHS=2
  TRAIN_TRAJ=600; TRAIN_UNIF=600; EVAL_TRAJ=300; EVAL_UNIF=300; LIMIT=20
  grep -E 'maze_b_s1002|rooms_nb_s1001|open_b_s1001' $TRAIN_LIST > "$WORK/lists/train_maps.txt"
  grep -E 'maze_b_s2001|open_nb_s2001' $VAL_SET > "$WORK/lists/val_set.txt"
  grep -E 'rooms_b_s3001|loops_a_wrap' $TEST_SET > "$WORK/lists/test_set.txt"
  TRAIN_LIST="$WORK/lists/train_maps.txt"; VAL_SET="$WORK/lists/val_set.txt"; TEST_SET="$WORK/lists/test_set.txt"
  if [ -f $TRAIN_SET ]; then
    grep -E 'maze_b_s1002|rooms_nb_s1001|open_b_s1001' $TRAIN_SET > "$WORK/lists/train_set.txt"
    TRAIN_SET="$WORK/lists/train_set.txt"
  fi
  for kv in "${SETS[@]}"; do
    case "${kv%%=*}" in
      HEADS|OBS|SEEDS|EPOCHS|TRAIN_TRAJ|TRAIN_UNIF|EVAL_TRAJ|EVAL_UNIF|LIMIT) declare "${kv%%=*}=${kv#*=}";;
      *) echo "run_imit.sh: --set ${kv%%=*} is not allowed" >&2; exit 2;;
    esac
  done
elif [ ${#SETS[@]} -gt 0 ]; then
  echo "run_imit.sh: --set is only allowed with --smoke" >&2; exit 2
fi

# --- stamp: what this WORK / OUT directory holds ---------------------------------------------
# Every skip-if-exists below trusts an existing file, so a directory may only ever be used with
# one set of sizes and map lists. (jobs and the table cache do not change any result.)
list_sum() { grep -v '^#' "$1" | awk 'NF' | cksum | awk '{print $1}'; }
STAMP="imit-stamp-v1
smoke=$SMOKE
heads=$HEADS
obs=$OBS
seeds=$SEEDS
epochs=$EPOCHS
train_traj=$TRAIN_TRAJ
train_unif=$TRAIN_UNIF
eval_traj=$EVAL_TRAJ
eval_unif=$EVAL_UNIF
limit=$LIMIT
opponents=$OPPONENTS
data_seed=$DATA_SEED
threads=$THREADS
train_list=$(list_sum "$TRAIN_LIST")
val_set=$(list_sum "$VAL_SET")
test_set=$(list_sum "$TEST_SET")"
for d in "$WORK" "$OUT"; do
  if [ -f "$d/STAMP" ]; then
    if [ "$(cat "$d/STAMP")" != "$STAMP" ]; then
      echo "run_imit.sh: $d was filled by a run with other settings; use another directory or remove it." >&2
      diff <(cat "$d/STAMP") <(echo "$STAMP") >&2 || true
      exit 1
    fi
  else
    # A directory with outputs but no stamp predates the stamp: its sizes are unknown.
    if [ -n "$(find "$d/data" "$d/models" "$d/states" "$d/episodes" "$d/train" -mindepth 1 -print -quit 2>/dev/null)" ]; then
      echo "run_imit.sh: $d holds outputs but no STAMP (unknown settings); use another directory or remove it." >&2
      exit 1
    fi
    echo "$STAMP" > "$d/STAMP"
  fi
done

maps_of() { grep -v '^#' "$1" | awk 'NF {print $1}'; }
name_of() { basename "$1" .txt; }
has_stage() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
labels() { cat "$OUT/LABELS"; }
log() { echo "[run_imit $(date +%H:%M:%S)] $*" >&2; }

# ---------------------------------------------------------------------------------------------
if has_stage oracle; then
  log "oracle: tables and statistics"
  mkdir -p "$OUT/oracle"
  for split in train val test; do
    case $split in train) list=$TRAIN_LIST;; val) list=$VAL_SET;; test) list=$TEST_SET;; esac
    for f in $(maps_of "$list"); do
      n=$(name_of "$f")
      [ -s "$OUT/oracle/$n.tsv" ] && continue
      "$BIN/pm_oracle" --map "$f" --threads 4 --cache "$WORK/tables" --stats-out "$OUT/oracle/$n.tsv"
    done
  done
  python3 -I scripts/imit_report.py oracle --out "$OUT" --train "$TRAIN_LIST" --val "$VAL_SET" --test "$TEST_SET"
  log "oracle: labels = $(labels)"
fi

if [ ! -s "$OUT/LABELS" ]; then echo "run_imit.sh: $OUT/LABELS missing (run the oracle stage)" >&2; exit 1; fi
L=$(labels)
if [ "$L" = STOP ]; then echo "run_imit.sh: the label rule says STOP (see $OUT/ORACLE.md)" >&2; exit 1; fi

# ---------------------------------------------------------------------------------------------
if has_stage starts; then
  log "starts: training-map start files"
  if [ "$SMOKE" = 0 ]; then
    {
      echo "# Imitation experiment: protocol-R starts of the 24 training maps (episodes on training maps),"
      echo "# <map> <starts> <opponent>, scripts/run_imit.sh"
      for f in $(maps_of "$TRAIN_LIST"); do
        n=$(name_of "$f")
        s=maps/e3/starts/${n}_imit_train.txt
        if [ -f "$s" ]; then
          "$BIN/pm_starts" --map "$f" --stream "startset-imit-train-$n" --count 200 --out "$s" --verify \
            --purpose "imitation train-map episodes: protocol R, stream startset-imit-train-$n seed 0 index draw, k=2, 200 starts (pm_starts --map)" >/dev/null
        else
          "$BIN/pm_starts" --map "$f" --stream "startset-imit-train-$n" --count 200 --out "$s" \
            --purpose "imitation train-map episodes: protocol R, stream startset-imit-train-$n seed 0 index draw, k=2, 200 starts (pm_starts --map)" >/dev/null
        fi
        echo "$f $s P5"
      done
    } > "$TRAIN_SET.tmp"
    mv "$TRAIN_SET.tmp" "$TRAIN_SET"
  elif [ ! -f "$TRAIN_SET" ]; then
    echo "run_imit.sh: --smoke needs maps/e3/imit_train_set.txt (run the starts stage without --smoke once)" >&2; exit 1
  fi
fi

# One map's labelled state set + oracle reference rollouts. $1 map file, $2 start file,
# $3 trajectory states, $4 uniform states, $5 holdout-every
gen_data() {
  local f=$1 s=$2 n; n=$(name_of "$1")
  local ds="$WORK/data/$n.$L.imitds" oc="$WORK/oracle/oracle_$n.csv"
  [ -s "$ds" ] && [ -s "$oc" ] && return 0
  "$BIN/pm_oracle" --map "$f" --threads 1 --cache "$WORK/tables" --labels "$L" \
      --dataset-out "$ds.tmp" --traj-states "$3" --unif-states "$4" --holdout-every "$5" \
      --seed "$DATA_SEED" --evaders P5 --exclude "$s" \
      --starts "$s" --starts-out "$oc.tmp" --opponents "$OPPONENTS" --limit "$LIMIT" \
      2>> "$WORK/logs/data.log"
  mv "$ds.tmp" "$ds"; mv "$oc.tmp" "$oc"
}
export -f gen_data name_of; export BIN WORK L DATA_SEED OPPONENTS LIMIT

if has_stage data; then
  log "data: labelled state sets (labels $L)"
  { grep -v '^#' "$TRAIN_SET" | awk -v a=$TRAIN_TRAJ -v b=$TRAIN_UNIF 'NF {print $1, $2, a, b, 10}'
    grep -v '^#' "$VAL_SET"   | awk -v a=$EVAL_TRAJ  -v b=$EVAL_UNIF  'NF {print $1, $2, a, b, 1}'
  } | xargs -r -P "$JOBS" -L 1 bash -c 'gen_data "$@"' _
fi

# ---------------------------------------------------------------------------------------------
run_name() { echo "$1_$(echo "$2" | tr '+' '-')_s$3"; }

if has_stage train; then
  log "train: $(echo $HEADS | wc -w) heads x $(echo $OBS | wc -w) obs x $(echo $SEEDS | wc -w) seeds, $JOBS at a time"
  for h in $HEADS; do for o in $OBS; do for s in $SEEDS; do
    r=$(run_name $h $o $s)
    [ -s "$WORK/models/$r/train.txt" ] && continue
    echo "$h $o $s $r"
  done; done; done | xargs -r -P "$JOBS" -L 1 bash -c '
    "$BIN/pm_imit" train head=$1 obs=$2 seed=$3 labels=$L epochs='"$EPOCHS"' threads='"$THREADS"' \
        train_maps='"$TRAIN_LIST"' val_maps='"$VAL_SET"' data_dir="$WORK/data" \
        out_dir="$WORK/models/$4" > "$WORK/logs/train_$4.log" 2>&1' _
  mkdir -p "$OUT/train"
  for h in $HEADS; do for o in $OBS; do for s in $SEEDS; do
    r=$(run_name $h $o $s)
    cp "$WORK/models/$r/train_log.csv" "$OUT/train/$r.train_log.csv"
    cp "$WORK/models/$r/train.txt" "$OUT/train/$r.train.txt"
  done; done; done
fi

# Every run must have finished training (train.txt is written last; best.pt exists from epoch 0).
require_models() {
  for h in $HEADS; do for o in $OBS; do for s in $SEEDS; do
    r=$(run_name $h $o $s)
    for x in train.txt best.pt last.pt; do
      if [ ! -s "$WORK/models/$r/$x" ]; then
        echo "run_imit.sh: $WORK/models/$r/$x missing: run $r has not finished training (run the train stage)" >&2
        exit 1
      fi
    done
  done; done; done
}

# State metrics of both checkpoints of every model on a split. $1 split name, $2 map list.
# best.pt rows carry the run name, last.pt rows "<run>@last".
eval_states() {
  mkdir -p "$OUT/states"
  for h in $HEADS; do for o in $OBS; do for s in $SEEDS; do
    r=$(run_name $h $o $s)
    [ -s "$OUT/states/$r.$1.csv" ] || echo "$r best $r $OUT/states/$r.$1.csv $1 $2"
    [ -s "$OUT/states/$r.last.$1.csv" ] || echo "$r last $r@last $OUT/states/$r.last.$1.csv $1 $2"
  done; done; done | xargs -r -P "$JOBS" -L 1 bash -c '
    "$BIN/pm_imit" states model="$WORK/models/$1/$2.pt" name=$3 split=$5 maps=$6 labels=$L \
        data_dir="$WORK/data" out="$4.tmp" 2>> "$WORK/logs/states.log" &&
    mv "$4.tmp" "$4"' _
}

# Episodes of every model (one process per run: best.pt and last.pt together, so that the
# order-(b) table of each map is built once for both) and of the reference policies on a set
# file. $1 split name, $2 set file. tables= adds the on-policy check against the oracle.
eval_episodes() {
  mkdir -p "$OUT/episodes"
  local refs="G4=heuristic:G4"
  if [ -n "$RL_SNAPSHOT" ] && [ -f "$RL_SNAPSHOT" ]; then refs="$refs;rl_pilot=snapshot:$RL_SNAPSHOT"; fi
  {
    [ -s "$OUT/episodes/refs.$1.csv" ] || echo "refs $1 $2 $refs"
    for h in $HEADS; do for o in $OBS; do for s in $SEEDS; do
      r=$(run_name $h $o $s)
      [ -s "$OUT/episodes/$r.$1.csv" ] && continue
      echo "$r $1 $2 $r=imit:$WORK/models/$r/best.pt;$r@last=imit:$WORK/models/$r/last.pt"
    done; done; done
  } | xargs -r -P "$JOBS" -L 1 bash -c '
    "$BIN/pm_imit" episodes set=$3 split=$2 policies="$4" opponents=$OPPONENTS \
        oracle_dir="$WORK/oracle" tables="$WORK/tables" labels=$L limit=$LIMIT \
        out="$OUT/episodes/$1.$2.csv.tmp" 2>> "$WORK/logs/episodes_$1.log" &&
    mv "$OUT/episodes/$1.$2.csv.tmp" "$OUT/episodes/$1.$2.csv"' _
  # Oracle reference rows (pm_oracle rollouts on the same starts).
  mkdir -p "$OUT/oracle_rollouts"
  for f in $(maps_of "$2"); do cp "$WORK/oracle/oracle_$(name_of "$f").csv" "$OUT/oracle_rollouts/"; done
}
export OUT

if has_stage val; then
  log "val: state metrics and episodes on training and validation maps"
  require_models
  eval_states train "$TRAIN_LIST"
  eval_states val "$VAL_SET"
  eval_episodes train "$TRAIN_SET"
  eval_episodes val "$VAL_SET"
fi

# ---------------------------------------------------------------------------------------------
if has_stage test; then
  if [ -e "$OUT/TEST_DONE" ]; then echo "run_imit.sh: the test stage already ran ($OUT/TEST_DONE)" >&2; exit 1; fi
  require_models
  log "test: the 18 held-out maps (once)"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/TEST_STARTED"
  grep -v '^#' "$TEST_SET" | awk -v a=$EVAL_TRAJ -v b=$EVAL_UNIF 'NF {print $1, $2, a, b, 1}' |
    xargs -r -P "$JOBS" -L 1 bash -c 'gen_data "$@"' _
  eval_states test "$TEST_SET"
  eval_episodes test "$TEST_SET"
  mv "$OUT/TEST_STARTED" "$OUT/TEST_DONE"
fi

if has_stage report; then
  log "report"
  python3 -I scripts/imit_report.py report --out "$OUT" --train "$TRAIN_LIST" --val "$VAL_SET" --test "$TEST_SET"
fi
log "done"
