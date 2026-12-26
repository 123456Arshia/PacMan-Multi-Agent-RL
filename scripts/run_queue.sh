#!/usr/bin/env bash
# Run a list of pm_train jobs, at most P at a time, detached from the calling shell.
#
#   scripts/run_queue.sh <jobs.txt> <out_root> [P] [TEMPLATE]
#
# jobs.txt: one job per line, "<name> <pm_train --set arguments...>" (lines starting with # are ignored).
# Each job runs: build/final/src/app/pm_train --config <TEMPLATE> --set out_dir=<out_root>/<name> <args>
# and writes its console output to <out_root>/<name>.out. When every job has finished, <out_root>/ALL_DONE
# is created with one line per job: name, exit code.
# TEMPLATE defaults to configs/e1_template.cfg; a path without '/' is taken from configs/ (e.g.
# e3_template.cfg). The environment variable PM_TRAIN overrides the pm_train binary (default
# build/final/src/app/pm_train). A template that sets maps_file, opponent_mix or val_set is refused
# (exit 2, nothing started) if the binary has no multi-map support, and a template or jobs file
# that sets opponent_schedule if the binary has no opponent curriculum.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="$1"; OUT="$2"; P="${3:-4}"; TEMPLATE="${4:-e1_template.cfg}"
case "$TEMPLATE" in */*) ;; *) TEMPLATE="$ROOT/configs/$TEMPLATE" ;; esac
[ -f "$TEMPLATE" ] || { echo "run_queue.sh: no template $TEMPLATE" >&2; exit 2; }
BIN="${PM_TRAIN:-$ROOT/build/final/src/app/pm_train}"
[ -x "$BIN" ] || { echo "run_queue.sh: no pm_train binary $BIN (set PM_TRAIN)" >&2; exit 2; }
# A template with multi-map keys needs a pm_train built with multi-map support (older binaries reject
# the keys with "config: unknown key" and every job would fail during config parsing).
if grep -qE '^[[:space:]]*(maps_file|opponent_mix|val_set)[[:space:]]*=[[:space:]]*[^[:space:]]' "$TEMPLATE" &&
   ! grep -q 'maps_file' "$BIN"; then
  echo "run_queue.sh: $TEMPLATE sets maps_file/opponent_mix/val_set, but $BIN predates the multi-map" >&2
  echo "  trainer; rebuild it from the current sources or set PM_TRAIN=<build>/src/app/pm_train" >&2
  exit 2
fi
# The same for the opponent curriculum key, set in the template or by a job's --set arguments.
if { grep -qE '^[[:space:]]*opponent_schedule[[:space:]]*=[[:space:]]*[^[:space:]]' "$TEMPLATE" ||
     grep -vE '^[[:space:]]*#' "$JOBS" 2>/dev/null | grep -qE '(^|[[:space:]])opponent_schedule='; } &&
   ! grep -q 'opponent_schedule' "$BIN"; then
  echo "run_queue.sh: $TEMPLATE or $JOBS sets opponent_schedule, but $BIN predates the opponent" >&2
  echo "  curriculum; rebuild it from the current sources or set PM_TRAIN=<build>/src/app/pm_train" >&2
  exit 2
fi
mkdir -p "$OUT"
rm -f "$OUT/ALL_DONE"
: >"$OUT/exit_codes.txt"

run_one() {
  local name="$1"; shift
  "$BIN" --config "$TEMPLATE" --set "out_dir=$OUT/$name" "$@" --quiet >"$OUT/$name.out" 2>&1
  echo "$name $?" >>"$OUT/exit_codes.txt"
}
export -f run_one
export BIN ROOT OUT TEMPLATE

grep -vE '^\s*(#|$)' "$JOBS" | while read -r line; do printf '%s\n' "$line"; done |
  xargs -P "$P" -I{} bash -c 'run_one {}'
cp "$OUT/exit_codes.txt" "$OUT/ALL_DONE"
