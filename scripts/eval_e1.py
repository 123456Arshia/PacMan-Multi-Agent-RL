#!/usr/bin/env python3
"""Evaluate the E1 runs (docs/EXPERIMENT_PLAN.md sections 6.4-6.5, 7.2).

For every finished run in runs/e1/<arm>_s<seed>/:
  1. checkpoint selection on validation: the snapshot with the highest validation capture rate in
     val.csv (ties: lower RMST, then the earlier step);
  2. evaluation epsilon chosen on validation (loops_a_val vs P5) from EPS_GRID (ties: smaller eps);
  3. test conditions at the validated epsilon and at epsilon 0.
Scripted teams G0-G5 get the same treatment (validated epsilon from results/baselines/loops_a_P5_val.csv),
and untrained networks of each arm are evaluated as a control.

Outputs go to results/e1/: selection.csv, eval_summary.csv (one row per policy x condition x eps),
and per-episode CSVs for the primary condition only (results/e1/episodes/).

Usage: python3 -I scripts/eval_e1.py [--runs runs/e1] [--limit N] [--jobs 4] [--only RUN]
"""
import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "build/final/src/app/pm_eval")
EPS_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
# (name, map, opponent, start file)
CONDITIONS = [
    ("c1_loops_a_P5", "loops_a", "P5", "maps/starts/loops_a_test.txt"),
    ("c2_loops_b_P5", "loops_b", "P5", "maps/starts/loops_b_test.txt"),
    ("c3_vendored_P5", "vendored", "P5", "maps/starts/vendored_test.txt"),
    ("c4_loops_a_P3", "loops_a", "P3", "maps/starts/loops_a_test.txt"),
    ("c5_branch_a_P5", "branch_a", "P5", "maps/starts/branch_a_test.txt"),
    ("c6_loops_a_P5eta", "loops_a", "P5eta:0.1", "maps/starts/loops_a_test.txt"),
]
PRIMARY = "c1_loops_a_P5"
VAL = ("val", "loops_a", "P5", "maps/starts/loops_a_val.txt")


def run_eval(policy, cond, eps_list, out_csv, summary_csv, limit):
    name, mp, opp, starts = cond
    cmd = [EVAL, "--policy", policy, "--map", mp, "--opp", opp, "--starts", os.path.join(ROOT, starts),
           "--out", out_csv, "--summary", summary_csv, "--eps", ",".join(str(e) for e in eps_list),
           "--golden-dir", os.path.join(ROOT, "configs"), "--threads", "1"]
    if limit:
        cmd += ["--limit", str(limit)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"pm_eval failed ({policy}, {name}): {r.stderr.strip()[-400:]}")
    with open(summary_csv) as f:
        return list(csv.DictReader(f))


def best_eps(rows):
    rows = sorted(rows, key=lambda r: (-float(r["capture_rate"]), float(r["eps"])))
    return float(rows[0]["eps"]), float(rows[0]["capture_rate"])


def select_checkpoint(run_dir):
    with open(os.path.join(run_dir, "val.csv")) as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if os.path.exists(os.path.join(run_dir, r["snapshot"]))]
    rows.sort(key=lambda r: (-float(r["capture_rate"]), float(r["rmst"]), int(r["joint_step"])))
    return rows[0]


def evaluate_policy(label, policy, eps_val, out_dir, limit, kind):
    """eps_val: validated epsilon (None -> choose on validation here)."""
    os.makedirs(out_dir, exist_ok=True)
    out = []
    if eps_val is None:
        vs = run_eval(policy, VAL, EPS_GRID, os.path.join(out_dir, f"{label}_val_eps.csv"),
                      os.path.join(out_dir, f"{label}_val_eps_summary.csv"), limit)
        eps_val, val_rate = best_eps(vs)
        for r in vs:
            out.append(dict(policy=label, kind=kind, condition="val", **{k: r[k] for k in ("eps", "capture_rate", "rmst", "median_T")}))
    eps_list = sorted({0.0, eps_val})
    for cond in CONDITIONS:
        name = cond[0]
        ep_csv = os.path.join(out_dir, f"{label}_{name}.csv")
        rows = run_eval(policy, cond, eps_list, ep_csv, os.path.join(out_dir, f"{label}_{name}_summary.csv"), limit)
        if name != PRIMARY:
            os.remove(ep_csv)  # per-episode rows are kept for the primary condition only
        for r in rows:
            row = dict(policy=label, kind=kind, condition=name, eps=r["eps"], capture_rate=r["capture_rate"],
                       rmst=r["rmst"], median_T=r["median_T"])
            row["validated_eps"] = "1" if abs(float(r["eps"]) - eps_val) < 1e-12 else "0"
            out.append(row)
    return eps_val, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/e1")
    ap.add_argument("--out", default="results/e1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-baselines", action="store_true")
    a = ap.parse_args()
    runs_dir = os.path.join(ROOT, a.runs)
    out_dir = os.path.join(ROOT, a.out)
    ep_dir = os.path.join(out_dir, "episodes")
    os.makedirs(ep_dir, exist_ok=True)

    tasks = []  # (label, policy, eps_val, kind, extra)
    selection = []
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        if not os.path.isdir(d) or (a.only and name != a.only):
            continue
        rt = os.path.join(d, "run.txt")
        if not os.path.exists(rt):
            print(f"skip {name}: not finished", file=sys.stderr)
            continue
        status = [l.split("=", 1)[1].strip() for l in open(rt) if l.startswith("status=")][0]
        sel = select_checkpoint(d)
        arm, seed = name.rsplit("_s", 1)
        selection.append(dict(run=name, arm=arm, seed=seed, status=status, joint_step=sel["joint_step"],
                              val_capture_eps0=sel["capture_rate"], snapshot=os.path.join(a.runs, name, sel["snapshot"])))
        tasks.append((name, "snapshot:" + os.path.join(d, sel["snapshot"]), None, "learned"))
    if not a.skip_baselines and not a.only:
        with open(os.path.join(ROOT, "results/baselines/loops_a_P5_val.csv")) as f:
            bl = list(csv.DictReader(f))
        for g in ["G0", "G1", "G2", "G3", "G4", "G5"]:
            e, _ = best_eps([r for r in bl if r["policy"] == g])
            tasks.append((f"heuristic_{g}", f"heuristic:{g}", e, "scripted"))
        for arm in ["vdn", "shared", "independent"]:
            for s in range(3):
                tasks.append((f"untrained_{arm}_s{s}", f"untrained:{arm}:{s}", None, "untrained"))

    with open(os.path.join(out_dir, "selection.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(selection[0].keys()) if selection else ["run"])
        w.writeheader()
        w.writerows(selection)

    def work(t):
        label, policy, eps_val, kind = t
        e, rows = evaluate_policy(label, policy, eps_val, ep_dir, a.limit, kind)
        print(f"done {label}: validated eps {e}", file=sys.stderr, flush=True)
        return rows

    all_rows = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for rows in ex.map(work, tasks):
            all_rows.extend(rows)
    fields = ["policy", "kind", "condition", "eps", "validated_eps", "capture_rate", "rmst", "median_T"]
    path = os.path.join(out_dir, "eval_summary.csv" if not a.only else f"eval_summary_{a.only}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            r.setdefault("validated_eps", "")
            w.writerow(r)
    print(f"wrote {path} ({len(all_rows)} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
