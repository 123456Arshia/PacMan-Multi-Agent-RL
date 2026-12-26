#!/usr/bin/env python3
"""Evaluate E3 (multi-map training) on the held-out test maps: results/e3/PROTOCOL.md.

Policies (PROTOCOL.md section 1):
  * the E3 runs in runs/e3/<arm>_s<seed>/: finished runs, and runs whose run.txt still says RUNNING
    but whose pm_train process is gone (crashed or killed: status CRASHED_*, evaluated like any failed
    run); live runs only with --allow-running (smoke tests);
  * the scripted baseline G4 eps 0 (selected on validation, results/e3_baselines/SELECTED.md);
  * untrained controls untrained:<arm>:<s>, s in {0, 1};
  * the 30 E1 models (results/e1/selection.csv) at their E1-validated eps.

Steps:
  1. checkpoint selection per E3 run from val.csv (highest mean validation capture, ties: lower mean
     RMST, then the earlier step; only snapshots on disk);
  2. evaluation eps for E3 runs and untrained controls on the 6 validation maps vs P5, grid
     {0, 0.05, 0.1, 0.2, 0.3} (highest mean capture, ties: smaller eps); E3 runs also check that the
     eps-0 validation reproduces the trainer's val_detail.csv;
  3. the 18 test maps of maps/e3/test_set.txt vs P5 (primary) and vs P3 (secondary), 500 starts each,
     at {0, validated eps} in one pm_eval call per (policy, map, opponent);
  4. G4 vs P5 is reused from results/e3_baselines/ when the start-file hashes match and a re-run of
     two maps reproduces the stored numbers; otherwise it is re-run.

Resumable and idempotent: each (policy, phase, map, opponent) is one pm_eval call whose summary is
written atomically to <out>/units/<policy>/<phase>__<map>__<opp>.csv (with --limit N:
<out>/units_limit<N>/, so a smoke test never replaces a full unit). A unit is skipped when that
summary is complete (expected policy and checkpoint, eps set, H, seed, start count and start-file
sha256, and its per-episode file, with one complete row per start, when one is kept). The output
tables are rebuilt from the unit files on every invocation and always cover every known policy, all 6
validation maps, all 18 test maps and both opponents: --only/--e1/--untrained/--scripted/--maps/--opps
only restrict which units are RUN by this invocation.

Start guard: without --allow-running the script refuses to run units while training is not finished
(a live pm_train writes under runs/e3, or runs/e3/ALL_DONE is missing and not all 12 run directories
exist). --dry-run only lists units (worst-case eps placeholder for policies not yet validated) and
prints a wall-time estimate; it writes nothing.

Outputs (<out>, default results/e3): selection.csv, eps_selection.csv, eval_summary.csv,
episodes/<policy>__<map>.csv (test maps vs P5 at the validated eps only), units/, manifest.txt,
invocations.log. --limit is refused when <out> is results/e3.

Usage:
  python3 -I scripts/eval_e3.py [--jobs 4] [--out results/e3] [--only RUN[,RUN]] [--e1 all|none|LIST]
      [--untrained all|none|LIST] [--scripted yes|no] [--maps NAME[,NAME]] [--opps P5,P3]
      [--limit N] [--allow-running] [--bin build/final/src/app/pm_eval] [--dry-run]
--only RUN restricts the run to those E3 runs: unless given explicitly, --e1 and --untrained then
default to none and --scripted to no. Unknown names in --only/--e1/--untrained/--maps are an error.
Smoke test (one run, tiny subsets; never in results/):
  python3 -I scripts/eval_e3.py --out /tmp/claude-0/e3eval_scratch/fix/out --only vdn_s0 --e1 vdn_s0 \\
      --untrained shared_s1 --scripted yes --maps rooms_b_s2001,loops_a,rooms_b_s3001 --limit 5 --jobs 1 \\
      --allow-running
"""
import argparse
import csv
import datetime
import hashlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BIN = "build/final/src/app/pm_eval"
TEST_SET = "maps/e3/test_set.txt"
VAL_SET = "maps/e3/val_set.txt"
STATS = "maps/e3/STATS.tsv"
BASELINE_DIR = "results/e3_baselines"
E1_DIR = "results/e1"
E3_RUNS = "runs/e3"

EPS_GRID = (0.0, 0.05, 0.1, 0.2, 0.3)
ARMS = ("vdn", "shared", "independent")
UNTRAINED_SEEDS = (0, 1)
E3_SEEDS = (0, 1, 2, 3)
EXPECTED_RUNS = tuple(f"{a}_s{s}" for a in ARMS for s in E3_SEEDS)
DRY_RUN_EPS_PLACEHOLDER = 0.05   # dry run only: worst case (two eps values) for not-yet-validated policies
H = 100
EVAL_SEED = 0
OPPS = ("P5", "P3")
PRIMARY_OPP = "P5"
G4_LABEL, G4_SPEC = "G4_eps0", "heuristic:G4:0"
G4_VERIFY_MAPS = ("loops_a", "rooms_b_s3001")

GROUPS = {
    "in_family": ("maze_b_s3001", "maze_nb_s3001", "rooms_b_s3001", "rooms_nb_s3001", "open_b_s3001",
                  "open_nb_s3001"),
    "handcrafted": ("loops_a", "loops_b", "branch_a", "vendored", "arena_pillars", "choke_rooms"),
    "borderless": ("loops_a_wrap", "loops_b_wrap", "branch_a_wrap", "arena_pillars_wrap", "choke_rooms_wrap"),
    "vendored_wrap": ("vendored_wrap",),
}
GROUP_OF = {m: g for g, ms in GROUPS.items() for m in ms}
RUN_RE = re.compile(r"^(vdn|shared|independent)_s(\d+)$")
SNAP_RE = re.compile(r"snap_(\d+)\.pt$")
SEC_PER_EPISODE = 0.022      # one core, 100-step episode (scheduling estimate only)
TABLE_FACTOR_1THREAD = 1.8   # STATS.tsv build_s was measured with 2 threads

SUMMARY_FIELDS = ["policy", "kind", "arm", "seed", "phase", "map", "group", "opp", "eps", "validated_eps",
                  "is_validated", "capture_rate", "rmst", "median_T", "starts", "captures", "timeouts",
                  "cycle_frac", "interceptions", "sandwiches", "bunching", "checkpoint", "source",
                  "starts_sha256"]


def rel(p):
    r = os.path.relpath(p, ROOT)
    return p if r.startswith("..") else r


def absr(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


_sha_cache = {}


def sha256_file(path):
    path = absr(path)
    if path not in _sha_cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _sha_cache[path] = h.hexdigest()
    return _sha_cache[path]


_count_cache = {}


def count_starts(path):
    path = absr(path)
    if path not in _count_cache:
        with open(path) as f:
            _count_cache[path] = sum(1 for l in f if l.strip() and not l.startswith("#"))
    return _count_cache[path]


def fmt_eps(e):
    return f"{e:g}"


def same_eps(a, b):
    return abs(float(a) - float(b)) < 1e-9


def read_set(path):
    """Lines '<map file> <starts file> <opponent>' -> list of dicts (name = map file stem)."""
    out = []
    with open(absr(path)) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            mp, st, opp = line.split()
            out.append(dict(name=os.path.splitext(os.path.basename(mp))[0], map=mp, starts=st, opp=opp))
    return out


def build_seconds():
    """Map name -> P5 table build seconds (2 threads) from maps/e3/STATS.tsv, for scheduling only."""
    out = {}
    try:
        with open(absr(STATS)) as f:
            for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"):
                try:
                    out[r["name"]] = float(r["build_s"])
                except (KeyError, ValueError):
                    pass
    except OSError:
        pass
    return out


# ---------------------------------------------------------------------------------------------
# Policies


def live_trainer_dirs():
    """Realpaths of the out_dir of every live pm_train process (read-only scan of /proc; never signals)."""
    out = set()
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [x.decode(errors="replace") for x in f.read().split(b"\0") if x]
            if not argv or os.path.basename(argv[0]) != "pm_train":
                continue
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            continue
        for x in argv:
            if x.startswith("out_dir="):
                out.add(os.path.realpath(os.path.join(cwd, x.split("=", 1)[1])))
    return out


def queue_exit_codes(runs_dir):
    """run name -> exit code recorded by scripts/run_queue.sh (exit_codes.txt / ALL_DONE)."""
    out = {}
    for name in ("exit_codes.txt", "ALL_DONE"):
        try:
            with open(os.path.join(runs_dir, name)) as f:
                for l in f:
                    parts = l.split()
                    if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                        out[parts[0]] = int(parts[1])
        except OSError:
            pass
    return out


def run_status(run_dir, live, codes):
    """status= of run.txt. A run.txt that still says RUNNING is CRASHED_* when no live pm_train writes to
    the directory (pm_train rewrites run.txt only on a normal return; PROTOCOL 1)."""
    p = os.path.join(run_dir, "run.txt")
    if not os.path.exists(p):
        return "NO_RUN_TXT"
    status = "UNKNOWN"
    with open(p) as f:
        for l in f:
            if l.startswith("status="):
                status = l.split("=", 1)[1].strip()
                break
    if status == "RUNNING" and os.path.realpath(run_dir) not in live:
        name = os.path.basename(os.path.normpath(run_dir))
        status = f"CRASHED_exit{codes[name]}" if name in codes else "CRASHED_no_process"
    return status


def training_guard(runs_dir, live):
    """None if training is finished, else the reason it is not (start guard)."""
    rr = os.path.realpath(runs_dir)
    busy = sorted(os.path.basename(d) for d in live if d.startswith(rr + os.sep))
    if busy:
        return f"pm_train is still running for {', '.join(busy)}"
    if os.path.exists(os.path.join(runs_dir, "ALL_DONE")):
        return None
    missing = [r for r in EXPECTED_RUNS if not os.path.isdir(os.path.join(runs_dir, r))]
    if missing:
        return f"{rel(runs_dir)}/ALL_DONE is missing and {len(missing)} run directories do not exist yet"
    return None


def select_checkpoint(run_dir):
    """PROTOCOL 2: highest val capture (mean over maps), ties lower mean RMST, then earlier step.
    Only rows whose snapshot exists on disk. Returns (row, n_considered, last_step) or (None, 0, None)."""
    p = os.path.join(run_dir, "val.csv")
    if not os.path.exists(p):
        return None, 0, None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    last = max((int(r["joint_step"]) for r in rows), default=None)
    rows = [r for r in rows if r.get("snapshot") and os.path.exists(os.path.join(run_dir, r["snapshot"]))]
    if not rows:
        return None, 0, last
    rows.sort(key=lambda r: (-float(r["capture_rate"]), float(r["rmst"]), int(r["joint_step"])))
    return rows[0], len(rows), last


def val_detail(run_dir, step):
    """map name -> (capture_rate, rmst) of the trainer's validation at joint_step == step."""
    p = os.path.join(run_dir, "val_detail.csv")
    out = {}
    if os.path.exists(p):
        with open(p) as f:
            for r in csv.DictReader(f):
                if int(r["joint_step"]) == step:
                    out[r["map"]] = (float(r["capture_rate"]), float(r["rmst"]))
    return out


def snapshot_checkpoint(path):
    m = SNAP_RE.search(path)
    return f"{os.path.basename(path)}@{int(m.group(1))}" if m else None


def e3_policies(runs_dir, allow_running, notes, live, codes):
    pols, selection = [], []
    if not os.path.isdir(runs_dir):
        notes.append(f"no E3 run directory {rel(runs_dir)}")
        return pols, selection
    for name in EXPECTED_RUNS:
        if not os.path.isdir(os.path.join(runs_dir, name)):
            notes.append(f"missing E3 run {name}: no directory {rel(os.path.join(runs_dir, name))}"
                         + (f" (queue exit code {codes[name]})" if name in codes else ""))
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        m = RUN_RE.match(name)
        if not m or not os.path.isdir(d):
            continue
        arm, seed = m.group(1), int(m.group(2))
        status = run_status(d, live, codes)
        if status == "RUNNING" and not allow_running:
            notes.append(f"skip {name}: still RUNNING (live pm_train)")
            continue
        if status.startswith("CRASHED"):
            notes.append(f"{name}: run.txt says RUNNING but no pm_train is alive: {status}, evaluated as a failed run")
        sel, n_cons, last = select_checkpoint(d)
        if sel is None:
            notes.append(f"skip {name} ({status}): no validation row with a snapshot on disk (reported as missing)")
            continue
        snap = os.path.join(d, sel["snapshot"])
        per_map = {k: sel[k] for k in sel if k.startswith("capture_L")}
        selection.append(dict(run=name, arm=arm, seed=seed, status=status, joint_step=int(sel["joint_step"]),
                              snapshot=rel(snap), val_capture=sel["capture_rate"], val_rmst=sel["rmst"],
                              **per_map, snapshots_considered=n_cons, last_val_step=last))
        pols.append(dict(label=name, kind="learned", arm=arm, seed=seed, spec="snapshot:" + snap,
                         pm_name="snapshot:" + arm, checkpoint=snapshot_checkpoint(snap), fixed=False,
                         eps=None, eps_source="validation", run_dir=d, step=int(sel["joint_step"])))
    return pols, selection


def untrained_policies():
    return [dict(label=f"untrained_{a}_s{s}", kind="untrained", arm=a, seed=s, spec=f"untrained:{a}:{s}",
                 pm_name=f"untrained:{a}:{s}", checkpoint=None, fixed=False, eps=None, eps_source="validation")
            for a in ARMS for s in UNTRAINED_SEEDS]


def scripted_policies():
    with open(absr(os.path.join(BASELINE_DIR, "SELECTED.md"))) as f:
        txt = f.read()
    if "Selected: **G4 with eps = 0**" not in txt:
        raise SystemExit("results/e3_baselines/SELECTED.md no longer selects G4 eps 0; update PROTOCOL first")
    return [dict(label=G4_LABEL, kind="scripted", arm="G4", seed="", spec=G4_SPEC, pm_name=G4_SPEC,
                 checkpoint=None, fixed=True, eps=0.0, eps_source="SELECTED.md (validation, e3_baselines)")]


def e1_policies(notes):
    sel_p, ev_p = absr(os.path.join(E1_DIR, "selection.csv")), absr(os.path.join(E1_DIR, "eval_summary.csv"))
    if not os.path.exists(sel_p):
        notes.append("no results/e1/selection.csv: E1 models skipped")
        return []
    eps = {}
    if os.path.exists(ev_p):
        with open(ev_p) as f:
            for r in csv.DictReader(f):
                if r["condition"] == "c1_loops_a_P5" and r["validated_eps"] == "1":
                    eps[r["policy"]] = float(r["eps"])
    pols = []
    with open(sel_p) as f:
        for r in csv.DictReader(f):
            snap = absr(r["snapshot"])
            if not os.path.exists(snap):
                notes.append(f"skip E1 {r['run']}: snapshot {r['snapshot']} missing")
                continue
            e = eps.get(r["run"])
            src = "E1 validation (loops_a)" if e is not None else "not recorded in E1: eps 0"
            pols.append(dict(label="e1_" + r["run"], kind="e1", arm=r["arm"], seed=int(r["seed"]),
                             spec="snapshot:" + snap, pm_name="snapshot:" + r["arm"],
                             checkpoint=snapshot_checkpoint(snap), fixed=False,
                             eps=e if e is not None else 0.0, eps_source=src))
    return pols


def pick(arg, pols, prefix, flag, known=None):
    """--e1/--untrained filter: 'all', 'none' or a comma list of '<arm>_s<seed>'. Unknown names: error."""
    if arg == "all":
        return pols
    if arg == "none":
        return []
    want = {prefix + x.strip() for x in arg.split(",") if x.strip()}
    have = {p["label"] for p in pols}
    bad = sorted(w[len(prefix):] for w in want - have)
    if bad:
        hint = "" if known is None else f" (known: {', '.join(sorted(k[len(prefix):] for k in known))})"
        raise SystemExit(f"{flag}: unknown or unavailable: {', '.join(bad)}{hint}")
    return [p for p in pols if p["label"] in want]


# ---------------------------------------------------------------------------------------------
# Units


def tree_names(limit):
    """Unit and episode directories: a --limit run never shares files with a full run."""
    return ("units", "episodes") if not limit else (f"units_limit{limit}", f"episodes_limit{limit}")


_procs, _procs_lock, _stopping = set(), threading.Lock(), threading.Event()


def _kill_children():
    with _procs_lock:
        procs = list(_procs)
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass


class Unit:
    """One pm_eval call: (policy, phase, map, opponent) with every eps value of that call."""

    def __init__(self, pol, phase, entry, opp, eps_list, out_dir, limit, keep_eps=None):
        self.pol, self.phase, self.opp = pol, phase, opp
        self.map_name, self.map_path, self.starts_path = entry["name"], entry["map"], entry["starts"]
        self.eps = sorted({0.0} if pol["fixed"] else set(eps_list))
        self.limit = limit
        n = count_starts(self.starts_path)
        self.n_expected = min(limit, n) if limit else n
        self.sha = sha256_file(self.starts_path)
        self.keep_eps = keep_eps
        units_dir, ep_dir = tree_names(limit)
        base = f"{phase}__{self.map_name}__{opp}"
        self.dir = os.path.join(out_dir, units_dir, pol["label"])
        self.path = os.path.join(self.dir, base + ".csv")
        self.log = os.path.join(self.dir, base + ".log")
        self.ep_path = (os.path.join(out_dir, ep_dir, f"{pol['label']}__{self.map_name}.csv")
                        if keep_eps is not None else None)

    def name(self):
        return f"{self.pol['label']}/{self.phase}/{self.map_name}/{self.opp}"

    def cost(self, build_s):
        t = build_s.get(self.map_name, 3.0) * TABLE_FACTOR_1THREAD if self.opp == "P5" else 0.0
        return t + SEC_PER_EPISODE * self.n_expected * len(self.eps)

    def episodes_ok(self):
        """The kept per-episode file has one complete row per start, all at keep_eps."""
        try:
            with open(self.ep_path, newline="") as f:
                rd = csv.reader(f)
                hdr = next(rd)
                ie = hdr.index("eps")
                n = 0
                for row in rd:
                    if len(row) != len(hdr) or not same_eps(row[ie], self.keep_eps):
                        return False
                    n += 1
            return n == self.n_expected
        except (OSError, StopIteration, ValueError, csv.Error):
            return False

    def rows(self):
        """The unit's summary rows if complete and matching this unit, else None (also when malformed)."""
        if not os.path.exists(self.path):
            return None
        if self.ep_path is not None and not self.episodes_ok():
            return None
        try:
            with open(self.path, newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != len(self.eps):
                return None
            got = sorted(float(r["eps"]) for r in rows)
            if any(not same_eps(a, b) for a, b in zip(got, self.eps)):
                return None
            for r in rows:
                if None in r or any(v is None for v in r.values()):
                    return None
                float(r["capture_rate"]), float(r["rmst"])
                if (r["map"] != self.map_name or r["opp"] != self.opp or r["policy"] != self.pol["pm_name"]
                        or int(r["H"]) != H or int(r["seed"]) != EVAL_SEED or int(r["starts"]) != self.n_expected
                        or r["starts_sha256"] != self.sha):
                    return None
                if self.pol["checkpoint"] is not None and r["checkpoint"] != self.pol["checkpoint"]:
                    return None
        except (OSError, TypeError, ValueError, KeyError, csv.Error):
            return None
        return rows

    def run(self, binary):
        if _stopping.is_set():
            raise RuntimeError("not started (interrupted)")
        os.makedirs(self.dir, exist_ok=True)
        tmp_sum, tmp_out = self.path + ".tmp", self.path + ".episodes.tmp"
        for p in (tmp_sum, tmp_out):
            if os.path.exists(p):
                os.remove(p)
        cmd = [binary, "--policy", self.pol["spec"], "--map", absr(self.map_path), "--opp", self.opp,
               "--starts", absr(self.starts_path), "--out", tmp_out, "--summary", tmp_sum,
               "--H", str(H), "--seed", str(EVAL_SEED), "--golden-dir", os.path.join(ROOT, "configs"),
               "--threads", "1"]
        if not self.pol["fixed"]:
            cmd += ["--eps", ",".join(fmt_eps(e) for e in self.eps)]
        if self.limit:
            cmd += ["--limit", str(self.limit)]
        t0 = time.time()
        # Own session: a Ctrl-C reaches only this script, which then terminates the children (run_units).
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        with _procs_lock:
            _procs.add(proc)
        if _stopping.is_set():
            _kill_children()
        try:
            out, err = proc.communicate()
        finally:
            with _procs_lock:
                _procs.discard(proc)
        rc = proc.returncode
        dt = time.time() - t0
        with open(self.log, "w") as f:
            f.write("# " + " ".join(cmd) + "\n")
            f.write(f"# exit {rc}, {dt:.1f} s, {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
            f.write(out)
            f.write(err)
        if rc != 0:
            why = f"killed by signal {-rc}" if rc < 0 else f"exit code {rc}"
            msg = err.strip()[-400:] or "(no stderr)"
            raise RuntimeError(f"pm_eval failed for {self.name()} ({why}; log {rel(self.log)}): {msg}")
        if self.ep_path is not None:
            os.makedirs(os.path.dirname(self.ep_path), exist_ok=True)
            with open(tmp_out) as f, open(self.ep_path + ".tmp", "w", newline="") as g:
                rd = csv.reader(f)
                w = csv.writer(g)
                hdr = next(rd)
                w.writerow(hdr)
                ie = hdr.index("eps")
                for row in rd:
                    if same_eps(row[ie], self.keep_eps):
                        w.writerow(row)
            os.replace(self.ep_path + ".tmp", self.ep_path)
        os.remove(tmp_out)
        os.replace(tmp_sum, self.path)
        rows = self.rows()
        if rows is None:
            raise RuntimeError(f"unit {self.name()}: summary written but does not match the expected unit")
        return dt


def run_units(units, binary, jobs, build_s, dry_run, log):
    """Run every incomplete unit, longest first. Returns (n_run, failures).
    Ctrl-C: pending units are cancelled, running pm_eval children terminated, KeyboardInterrupt re-raised."""
    todo = [u for u in units if u.rows() is None]
    done = len(units) - len(todo)
    est = sum(u.cost(build_s) for u in todo)
    log(f"{len(units)} units: {done} already complete, {len(todo)} to run "
        f"(estimate {est / 3600:.1f} core-h, ~{est / 3600 / max(1, jobs):.1f} h wall at --jobs {max(1, jobs)})")
    if dry_run or not todo:
        for u in todo:
            log(f"  would run {u.name()} eps {','.join(fmt_eps(e) for e in u.eps)} n={u.n_expected}"
                + (" (eps placeholder: not validated yet)" if u.pol.get("_placeholder") else ""))
        return 0, []
    todo.sort(key=lambda u: (-u.cost(build_s), u.name()))
    failures = []
    n = 0
    ex = ThreadPoolExecutor(max_workers=max(1, jobs))
    try:
        futs = {ex.submit(u.run, binary): u for u in todo}
        for f in as_completed(futs):
            u = futs[f]
            try:
                dt = f.result()
                n += 1
                log(f"[{n + len(failures)}/{len(todo)}] done {u.name()} ({dt:.1f} s)")
            except Exception as e:  # keep going; failures are listed at the end
                failures.append((u.name(), str(e)))
                log(f"FAILED {u.name()}: {e}")
    except KeyboardInterrupt:
        _stopping.set()
        ex.shutdown(wait=False, cancel_futures=True)
        _kill_children()
        log(f"interrupted: pending units cancelled, running pm_eval terminated ({n} units finished); "
            "rerun the same command to resume")
        raise
    ex.shutdown(wait=True)
    return n, failures


# ---------------------------------------------------------------------------------------------
# Eps selection, reuse, assembly


def choose_eps(pol, val_entries, out_dir, limit, allow_provisional=False):
    """PROTOCOL 3 from the validation unit files over ALL validation maps.
    Returns (eps or None, {eps: mean capture}, status) with status 'complete', 'incomplete' or, only for a
    smoke test (--limit: allow_provisional), 'provisional k/6' when the eps is chosen from the k validation
    maps whose (limited) units exist. Never depends on the --maps/--opps filters of the invocation."""
    if pol["eps"] is not None:
        return pol["eps"], {}, "complete"

    def means_over(entries):
        caps = {e: [] for e in EPS_GRID}
        for entry in entries:
            rows = Unit(pol, "val", entry, PRIMARY_OPP, EPS_GRID, out_dir, limit).rows()
            if rows is None:
                return None
            for r in rows:
                for e in EPS_GRID:
                    if same_eps(r["eps"], e):
                        caps[e].append(float(r["capture_rate"]))
        return {e: sum(v) / len(v) for e, v in caps.items() if v} or None

    status = "complete"
    means = means_over(val_entries)
    if means is None and allow_provisional:
        have = [e for e in val_entries
                if Unit(pol, "val", e, PRIMARY_OPP, EPS_GRID, out_dir, limit).rows() is not None]
        if have:
            means = means_over(have)
            status = f"provisional {len(have)}/{len(val_entries)}"
    if means is None:
        return None, {}, "incomplete"
    best = sorted(means.items(), key=lambda kv: (-round(kv[1], 9), kv[0]))[0][0]
    return best, means, status


def g4_reuse(test_entries, verify_units, limit, assume_verified=False):
    """Reused G4 vs P5 rows from results/e3_baselines/ (PROTOCOL 4).
    Returns (rows by map, maps to re-run, verification text)."""
    status = []
    ok_verify = True
    for u in verify_units:
        rows = u.rows()
        stored = baseline_row(u.map_name)
        if rows is None or stored is None:
            ok_verify = False
            status.append(f"{u.map_name}: {'no stored row' if stored is None else 'verification unit missing'}")
            continue
        r = rows[0]
        same = (abs(float(r["capture_rate"]) - float(stored["capture_rate"])) < 5e-7
                and abs(float(r["rmst"]) - float(stored["rmst"])) < 5e-5)
        status.append(f"{u.map_name}: pm_eval capture {r['capture_rate']} rmst {r['rmst']} vs stored "
                      f"{stored['capture_rate']} {stored['rmst']} -> {'match' if same else 'MISMATCH'}")
        ok_verify = ok_verify and same
    if limit:
        status.append("verification skipped (--limit): reuse not verified in this smoke run")
        ok_verify = True
    elif not verify_units:
        status.append("no verification unit: reuse not verified")
        ok_verify = False
    elif not ok_verify and assume_verified:
        status.append("dry run: assuming the pending verification will match")
        ok_verify = True
    reused, rerun = {}, []
    for entry in test_entries:
        b = baseline_row(entry["name"])
        try:
            good = (ok_verify and b is not None and b["starts_sha256"] == sha256_file(entry["starts"])
                    and int(b["H"]) == H and int(b["seed"]) == EVAL_SEED and b["opp"] == "P5"
                    and int(b["starts"]) == count_starts(entry["starts"]))
        except (KeyError, TypeError, ValueError):
            good = False
        if good:
            reused[entry["name"]] = b
        else:
            rerun.append(entry["name"])
    return reused, rerun, status


def baseline_row(map_name):
    p = absr(os.path.join(BASELINE_DIR, f"test_{map_name}.csv"))
    if not os.path.exists(p):
        return None
    with open(p) as f:
        for r in csv.DictReader(f):
            if r["policy"] == "G4" and same_eps(r["eps"], 0.0) and r["opp"] == "P5":
                return r
    return None


def summary_row(pol, phase, map_name, opp, r, eps_val, source):
    e = float(r["eps"])
    return dict(policy=pol["label"], kind=pol["kind"], arm=pol["arm"], seed=pol["seed"], phase=phase,
                map=map_name, group=GROUP_OF.get(map_name, "val" if phase == "val" else ""), opp=opp,
                eps=fmt_eps(e), validated_eps="" if eps_val is None else fmt_eps(eps_val),
                is_validated="" if eps_val is None else ("1" if same_eps(e, eps_val) else "0"),
                capture_rate=r["capture_rate"], rmst=r["rmst"],
                median_T=r.get("median_T") or "-1.0", starts=r["starts"], captures=r.get("captures", ""),
                timeouts=r.get("timeouts", ""), cycle_frac=r.get("cycle_frac", ""),
                interceptions=r.get("interceptions", ""), sandwiches=r.get("sandwiches", ""),
                bunching=r.get("bunching", ""), checkpoint=r.get("checkpoint", ""), source=source,
                starts_sha256=r.get("starts_sha256", ""))


def write_csv(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


# ---------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=E3_RUNS)
    ap.add_argument("--out", default="results/e3")
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="first N starts only (smoke tests; separate units_limit<N>/ tree; refused in results/e3)")
    ap.add_argument("--only", default="", help="comma list of E3 runs to evaluate (default: all finished); "
                    "implies --e1 none --untrained none --scripted no unless those are given")
    ap.add_argument("--e1", default=None, help="all | none | comma list of E1 runs (e.g. vdn_s0); default all")
    ap.add_argument("--untrained", default=None, help="all | none | comma list (e.g. shared_s1); default all")
    ap.add_argument("--scripted", default=None, choices=["yes", "no"], help="default yes")
    ap.add_argument("--maps", default="", help="run only units of these maps (validation and test); "
                    "the tables still cover every map")
    ap.add_argument("--opps", default=",".join(OPPS), help="run only units vs these opponents; "
                    "the tables still cover both")
    ap.add_argument("--allow-running", action="store_true",
                    help="smoke tests: skip the training-finished guard and evaluate RUNNING runs")
    ap.add_argument("--dry-run", action="store_true", help="list the units that would run; write nothing")
    a = ap.parse_args()

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    a.e1 = a.e1 if a.e1 is not None else ("none" if only else "all")
    a.untrained = a.untrained if a.untrained is not None else ("none" if only else "all")
    a.scripted = a.scripted if a.scripted is not None else ("no" if only else "yes")

    out_dir = absr(a.out)
    if a.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if a.limit and os.path.realpath(out_dir) == os.path.realpath(absr("results/e3")):
        raise SystemExit("--limit is a smoke test and is refused in results/e3; use --out under /tmp")
    binary = absr(a.bin)
    if not os.path.exists(binary):
        raise SystemExit(f"pm_eval not found: {binary}")
    log_lines = []

    def log(msg):
        print(msg, file=sys.stderr, flush=True)
        log_lines.append(msg)

    runs_dir = absr(a.runs)
    live = live_trainer_dirs()
    codes = queue_exit_codes(runs_dir)
    guard = training_guard(runs_dir, live)
    if guard and not a.allow_running:
        if not a.dry_run:
            raise SystemExit(f"training not finished: {guard}. Run the evaluation only after "
                             f"{rel(runs_dir)}/ALL_DONE exists (--allow-running is for smoke tests only).")
        log(f"WARNING: training not finished ({guard}); a real run would refuse to start")

    all_test, all_val = read_set(TEST_SET), read_set(VAL_SET)
    for e in all_test:
        if e["name"] not in GROUP_OF:
            raise SystemExit(f"test map {e['name']} has no group")
    maps_filter = {m.strip() for m in a.maps.split(",") if m.strip()}
    bad = sorted(maps_filter - {e["name"] for e in all_test + all_val})
    if bad:
        raise SystemExit(f"--maps: unknown map(s) {', '.join(bad)} (not in {VAL_SET} or {TEST_SET})")
    opps = [o.strip() for o in a.opps.split(",") if o.strip()]
    for o in opps:
        if o not in OPPS:
            raise SystemExit(f"--opps: unknown opponent {o} (allowed: {', '.join(OPPS)})")
    if not opps:
        raise SystemExit("--opps: empty")
    test_entries = [e for e in all_test if not maps_filter or e["name"] in maps_filter]
    val_entries = [e for e in all_val if not maps_filter or e["name"] in maps_filter]
    if maps_filter:
        log(f"--maps: running units of {len(val_entries)} validation and {len(test_entries)} test maps only "
            "(the tables still cover every map)")
    if set(opps) != set(OPPS):
        log(f"--opps: running units vs {','.join(opps)} only (the tables still cover {','.join(OPPS)})")
    if a.limit:
        log(f"--limit {a.limit}: first {a.limit} starts only (PARTIAL evaluation, smoke test; "
            f"{tree_names(a.limit)[0]}/)")
    build_s = build_seconds()

    # Policy universe (tables cover all of it) and the active subset (units run now).
    notes = []
    e3, selection = e3_policies(runs_dir, a.allow_running, notes, live, codes)
    unt, scr, e1 = untrained_policies(), scripted_policies(), e1_policies(notes)
    universe = e3 + scr + unt + e1
    unknown = only - {p["label"] for p in e3}
    if unknown:
        for n in notes:
            log(n)
        raise SystemExit(f"--only: not available (unknown, missing, live without --allow-running, or no snapshot): "
                         f"{', '.join(sorted(unknown))}; available: {', '.join(p['label'] for p in e3) or 'none'}")
    active = ([p for p in e3 if not only or p["label"] in only]
              + (scr if a.scripted == "yes" else [])
              + pick(a.untrained, unt, "untrained_", "--untrained") + pick(a.e1, e1, "e1_", "--e1"))
    for n in notes:
        log(n)
    log(f"policies: {len(universe)} known, {len(active)} active "
        f"({sum(p['kind'] == 'learned' for p in active)} E3 runs)")

    # Stage A: validation units (eps choice) and the G4 reuse verification.
    stage_a = []
    for p in active:
        if p["eps"] is None:
            stage_a += [Unit(p, "val", e, PRIMARY_OPP, EPS_GRID, out_dir, a.limit) for e in val_entries]
    g4 = scr[0]
    verify_all = ([] if a.limit else
                  [Unit(g4, "verify", e, "P5", [0.0], out_dir, 0) for e in all_test if e["name"] in G4_VERIFY_MAPS])
    if a.scripted == "yes" and "P5" in opps:
        run_now = {e["name"] for e in test_entries}
        stage_a += [u for u in verify_all if u.map_name in run_now]
    n_a, fail_a = run_units(stage_a, binary, a.jobs, build_s, a.dry_run, log)

    # Eps per policy (whole universe, all six validation maps, from files). Only a smoke test (--limit) may
    # fall back to a provisional eps from the validation maps whose limited units exist.
    eps_of, eps_status, eps_rows = {}, {}, []
    for p in universe:
        e, means, st = choose_eps(p, all_val, out_dir, a.limit, allow_provisional=bool(a.limit))
        eps_of[p["label"]], eps_status[p["label"]] = e, st
        row = dict(policy=p["label"], kind=p["kind"], arm=p["arm"], seed=p["seed"],
                   validated_eps="" if e is None else fmt_eps(e), source=p["eps_source"],
                   val_maps=(st.split()[1].split("/")[0] if st.startswith("provisional") else len(all_val))
                   if p["eps"] is None else "",
                   val_starts_per_map=min(a.limit or 200, 200) if p["eps"] is None else "",
                   complete="1" if st == "complete" else "0", status=st)
        for g in EPS_GRID:
            row[f"val_capture_eps{fmt_eps(g)}"] = f"{means[g]:.6f}" if g in means else ""
        eps_rows.append(row)
    eps_fields = (["policy", "kind", "arm", "seed", "validated_eps", "source", "val_maps", "val_starts_per_map",
                   "complete", "status"] + [f"val_capture_eps{fmt_eps(g)}" for g in EPS_GRID])
    provisional = sorted(lab for lab, st in eps_status.items() if st.startswith("provisional"))

    # G4 vs P5 reuse (decided over all 18 maps).
    reused, g4_rerun, verify_status = g4_reuse(all_test, verify_all, a.limit, assume_verified=a.dry_run)
    for s in verify_status:
        log("G4 reuse: " + s)
    if g4_rerun:
        log(f"G4 vs P5 re-run with pm_eval on: {', '.join(g4_rerun)}")

    # Stage B: test units.
    def test_units(p, entries, opp_list, e):
        us = []
        for entry in entries:
            for opp in opp_list:
                if p["label"] == g4["label"] and opp == "P5" and entry["name"] not in g4_rerun:
                    continue
                keep = e if opp == PRIMARY_OPP else None
                us.append(Unit(p, "test", entry, opp, {0.0, e}, out_dir, a.limit, keep_eps=keep))
        return us

    stage_b = []
    for p in active:
        e = eps_of[p["label"]]
        if e is None:
            if a.dry_run and p["eps"] is None:
                stage_b += test_units(dict(p, _placeholder=True), test_entries, opps, DRY_RUN_EPS_PLACEHOLDER)
            else:
                log(f"skip tests of {p['label']}: validation incomplete")
            continue
        stage_b += test_units(p, test_entries, opps, e)
    n_b, fail_b = run_units(stage_b, binary, a.jobs, build_s, a.dry_run, log)

    if a.dry_run:
        log("dry run: nothing written")
        return

    # Assembly over the whole universe, all validation and test maps and both opponents.
    os.makedirs(out_dir, exist_ok=True)
    summary, missing_by = [], {}
    n_expected = 0

    def take(p, u, phase, e):
        nonlocal n_expected
        n_expected += 1
        rows = u.rows()
        if rows is None:
            missing_by[p["label"]] = missing_by.get(p["label"], 0) + 1
        for r in rows or []:
            summary.append(summary_row(p, phase, u.map_name, u.opp, r, e, "pm_eval"))

    for p in universe:
        e = eps_of[p["label"]]
        if p["eps"] is None:
            for entry in all_val:
                take(p, Unit(p, "val", entry, PRIMARY_OPP, EPS_GRID, out_dir, a.limit), "val", e)
        if p is g4:
            for u in verify_all:
                for r in u.rows() or []:
                    summary.append(summary_row(p, "verify", u.map_name, "P5", r, 0.0, "pm_eval"))
            for entry in all_test:
                if entry["name"] in reused:
                    n_expected += 1
                    summary.append(summary_row(p, "test", entry["name"], "P5", reused[entry["name"]], 0.0,
                                               "e3_baselines"))
        if e is None:
            n = len(all_test) * len(OPPS)
            n_expected += n
            missing_by[p["label"]] = missing_by.get(p["label"], 0) + n
            continue
        for u in test_units(p, all_test, OPPS, e):
            take(p, u, "test", e)
    n_missing = sum(missing_by.values())

    # selection.csv: E3 runs, with the eps choice and the val reproduction check.
    for s in selection:
        lab = s["run"]
        e = eps_of.get(lab)
        s["validated_eps"] = "" if e is None else fmt_eps(e)
        er = next((r for r in eps_rows if r["policy"] == lab), None)
        s["val_capture_at_validated_eps"] = er[f"val_capture_eps{fmt_eps(e)}"] if er and e is not None else ""
        pol = next(p for p in e3 if p["label"] == lab)
        if a.limit:
            s["val_reproduced"] = "n/a (partial evaluation)"
            continue
        det = val_detail(pol["run_dir"], pol["step"])
        res = []
        for entry in all_val:
            rows = Unit(pol, "val", entry, PRIMARY_OPP, EPS_GRID, out_dir, a.limit).rows()
            r0 = next((r for r in rows or [] if same_eps(r["eps"], 0.0)), None)
            if r0 is None or entry["name"] not in det:
                res.append(None)
                continue
            c, rm = det[entry["name"]]
            res.append(abs(float(r0["capture_rate"]) - c) < 5e-7 and abs(float(r0["rmst"]) - rm) < 5e-5)
        s["val_reproduced"] = ("not evaluated" if any(x is None for x in res)
                               else "yes" if all(res) else "NO (%d/%d maps differ)" % (res.count(False), len(res)))
    sel_fields = (["run", "arm", "seed", "status", "joint_step", "snapshot", "val_capture", "val_rmst"]
                  + [f"capture_L{i}" for i in range(1, 7)]
                  + ["snapshots_considered", "last_val_step", "validated_eps", "val_capture_at_validated_eps",
                     "val_reproduced"])
    write_csv(os.path.join(out_dir, "selection.csv"), selection, sel_fields)
    write_csv(os.path.join(out_dir, "eps_selection.csv"), eps_rows, eps_fields)
    write_csv(os.path.join(out_dir, "eval_summary.csv"), summary, SUMMARY_FIELDS)

    failures = fail_a + fail_b
    partial = bool(a.limit or provisional)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    man = [f"# E3 evaluation manifest (scripts/eval_e3.py), written {now}",
           f"argv={' '.join(sys.argv[1:])}", f"git_commit={git_commit()}",
           f"pm_eval={rel(binary)} sha256={sha256_file(binary)}",
           f"eval_e3.py sha256={sha256_file(os.path.abspath(__file__))}",
           f"test_set={TEST_SET} sha256={sha256_file(TEST_SET)}", f"val_set={VAL_SET} sha256={sha256_file(VAL_SET)}",
           f"H={H} eval_seed={EVAL_SEED} eps_grid={','.join(fmt_eps(e) for e in EPS_GRID)} threads=1",
           f"limit={a.limit}",
           "tables_cover=all known policies x 6 validation maps x 18 test maps x P5,P3 (whatever the filters)",
           f"maps_filter={','.join(sorted(maps_filter)) or 'none'} (units run by this invocation only)",
           f"opps={','.join(opps)} (units run by this invocation only)",
           f"training_guard={'finished' if not guard else guard}{' (overridden: --allow-running)' if guard and a.allow_running else ''}",
           f"provisional_eps={','.join(provisional) or 'none'}",
           f"partial={'yes' if partial else 'no'}",
           f"units_expected={n_expected}", f"units_missing={n_missing}",
           f"policies_known={len(universe)} e3_runs={','.join(p['label'] for p in e3) or 'none'}",
           f"units_run_this_invocation={n_a + n_b} failures={len(failures)}",
           f"g4_reused_maps={','.join(sorted(reused)) or 'none'}",
           f"g4_rerun_maps={','.join(g4_rerun) or 'none'}"]
    man += [f"missing_units_of {k}: {v}" for k, v in sorted(missing_by.items())]
    man += ["g4_verification " + s for s in verify_status]
    man += ["note " + n for n in notes]
    man += ["failure " + n + ": " + e for n, e in failures]
    with open(os.path.join(out_dir, "manifest.txt"), "w") as f:
        f.write("\n".join(man) + "\n")
    with open(os.path.join(out_dir, "invocations.log"), "a") as f:
        f.write(f"{now} argv={' '.join(sys.argv[1:])} units_run={n_a + n_b} failures={len(failures)} "
                f"summary_rows={len(summary)} units_missing={n_missing}\n")
    log(f"wrote {rel(out_dir)}/eval_summary.csv ({len(summary)} rows; {n_missing} of {n_expected} units missing), "
        f"selection.csv ({len(selection)} runs), eps_selection.csv, manifest.txt")
    if failures:
        log(f"{len(failures)} unit(s) failed; rerun the same command to retry them")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("eval_e3.py: interrupted; no table written by this invocation", file=sys.stderr)
        sys.exit(130)
