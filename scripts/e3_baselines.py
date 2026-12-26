#!/usr/bin/env python3
"""E3 scripted baselines (maps/e3/README.md); run with python3 -I from anywhere.

  python3 -I scripts/e3_baselines.py [--bin build/maps/src/app] [--threads 2] [--force]

Runs pm_baselines (G0-G5 x eps {0, 0.1, ..., 0.5} vs P5, one episode per start, eval-ties seed 0)
on every line of maps/e3/val_set.txt and maps/e3/test_set.txt and writes
results/e3_baselines/<val|test>_<map>.csv. Then selects the baseline on validation only: the
(rule, eps) with the highest mean capture rate over the validation maps (ties: higher mean RMST
loses, i.e. lower mean RMST wins; then the earlier rule, then the smaller eps), and writes
results/e3_baselines/SELECTED.md and summary tables (val_summary.csv, test_summary.csv).
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e3_baselines")
EPS = "0,0.1,0.2,0.3,0.4,0.5"


def read_set(path: str):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                m, s, o = line.split()
                out.append((m, s, o))
    return out


def map_name(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def run_set(kind: str, lines, exe: str, threads: int, force: bool):
    rows = []
    for m, s, o in lines:
        out = os.path.join(OUT, f"{kind}_{map_name(m)}.csv")
        if force or not os.path.exists(out):
            t0 = time.time()
            r = subprocess.run([exe, "--map", m, "--opp", o, "--starts", s, "--out", out,
                                "--eps-grid", EPS, "--policies", "G0..G5", "--threads",
                                str(threads), "--golden-dir", os.path.join(ROOT, "configs")],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                sys.stderr.write(r.stderr)
                raise SystemExit(f"e3_baselines: pm_baselines failed on {m}")
            print(f"  {kind} {map_name(m)}: {time.time() - t0:.1f}s", flush=True)
        with open(out) as f:
            for row in csv.DictReader(f):
                row["kind"] = kind
                rows.append(row)
    return rows


def key(row):
    return (row["policy"], float(row["eps"]))


def summarise(rows, maps):
    """{(rule, eps): (mean capture, mean rmst, per-map capture dict)}"""
    by = {}
    for r in rows:
        by.setdefault(key(r), {})[r["map"]] = (float(r["capture_rate"]), float(r["rmst"]))
    out = {}
    for k, per in by.items():
        if set(per) != set(maps):
            raise SystemExit(f"e3_baselines: {k} lacks maps {set(maps) - set(per)}")
        cap = sum(v[0] for v in per.values()) / len(per)
        rmst = sum(v[1] for v in per.values()) / len(per)
        out[k] = (cap, rmst, {m: v[0] for m, v in per.items()})
    return out


def write_summary(path: str, summ, maps) -> None:
    with open(path, "w", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["policy", "eps", "mean_capture", "mean_rmst"] + list(maps))
        for (rule, eps), (cap, rmst, per) in sorted(summ.items()):
            w.writerow([rule, f"{eps:g}", f"{cap:.4f}", f"{rmst:.3f}"] +
                       [f"{per[m]:.3f}" for m in maps])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "maps", "src", "app"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="rerun maps that already have a CSV")
    args = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    exe = os.path.join(os.path.abspath(args.bin), "pm_baselines")
    val = read_set(os.path.join(ROOT, "maps", "e3", "val_set.txt"))
    test = read_set(os.path.join(ROOT, "maps", "e3", "test_set.txt"))
    print("== validation maps", flush=True)
    vrows = run_set("val", val, exe, args.threads, args.force)
    print("== test maps", flush=True)
    trows = run_set("test", test, exe, args.threads, args.force)

    vmaps = [map_name(m) for m, _, _ in val]
    tmaps = [map_name(m) for m, _, _ in test]
    vs, ts = summarise(vrows, vmaps), summarise(trows, tmaps)
    write_summary(os.path.join(OUT, "val_summary.csv"), vs, vmaps)
    write_summary(os.path.join(OUT, "test_summary.csv"), ts, tmaps)
    rules = sorted({k[0] for k in vs})
    best = min(vs, key=lambda k: (-vs[k][0], vs[k][1], rules.index(k[0]), k[1]))
    cap, rmst, per = vs[best]
    ranking = sorted(vs, key=lambda k: (-vs[k][0], vs[k][1], rules.index(k[0]), k[1]))

    def starts_of(lines, m):
        return next(s for mm, s, _ in lines if map_name(mm) == m)

    L = []
    L.append("# E3 scripted baseline: selection on validation\n")
    L.append("Written by `python3 -I scripts/e3_baselines.py` (pm_baselines, G0-G5 x eps "
             "{0, 0.1, 0.2, 0.3, 0.4, 0.5} vs P5, one episode per start, eval-ties seed 0, H = 100, "
             "k = 2). Selection uses the six validation maps only (`maps/e3/val_set.txt`, 200 "
             "protocol-R starts each): the highest mean capture rate over the six maps; ties go to "
             "the lower mean RMST, then the earlier rule, then the smaller eps. Test maps were run "
             "with the same grid for reporting only and played no part in the choice.\n")
    L.append(f"## Selected: **{best[0]} with eps = {best[1]:g}**\n")
    L.append(f"Mean validation capture **{cap:.4f}** (mean RMST {rmst:.2f}).\n")
    L.append("| Validation map | capture |\n|---|---|")
    for m in vmaps:
        L.append(f"| {m} | {per[m]:.3f} |")
    L.append("\n## Top 10 (rule, eps) on validation\n")
    L.append("| rank | rule | eps | mean capture | mean RMST |\n|---|---|---|---|---|")
    for i, k in enumerate(ranking[:10]):
        L.append(f"| {i + 1} | {k[0]} | {k[1]:g} | {vs[k][0]:.4f} | {vs[k][1]:.2f} |")
    L.append("\n## Best eps per rule on validation\n")
    L.append("| rule | best eps | mean capture | capture at eps 0 |\n|---|---|---|---|")
    for rule in rules:
        ks = [k for k in vs if k[0] == rule]
        b = min(ks, key=lambda k: (-vs[k][0], vs[k][1], k[1]))
        L.append(f"| {rule} | {b[1]:g} | {vs[b][0]:.4f} | {vs[(rule, 0.0)][0]:.4f} |")
    L.append(f"\n## Selected baseline on the held-out test maps (reporting only)\n")
    L.append("500 protocol-R starts per map (`maps/e3/test_set.txt`). 'best of grid' is the "
             "best (rule, eps) for that map alone, chosen on the test starts, so it is an "
             "optimistic reference, not a baseline.\n")
    L.append(f"| Test map | {best[0]} eps {best[1]:g} | best of grid (rule, eps) |\n|---|---|---|")
    for m in tmaps:
        bk = max(ts, key=lambda k: (ts[k][2][m], -k[1]))
        L.append(f"| {m} | {ts[best][2][m]:.3f} | {ts[bk][2][m]:.3f} ({bk[0]}, {bk[1]:g}) |")
    groups = {"in-family (generated)": [m for m in tmaps if "_s3" in m],
              "handcrafted (bordered)": [m for m in tmaps if "_s3" not in m and
                                         not m.endswith("_wrap")],
              "handcrafted borderless": [m for m in tmaps if m.endswith("_wrap")]}
    L.append("\n| Test group | maps | mean capture of the selected baseline |\n|---|---|---|")
    for g, ms in groups.items():
        if ms:
            L.append(f"| {g} | {len(ms)} | "
                     f"{sum(ts[best][2][m] for m in ms) / len(ms):.3f} |")
    L.append("\nFiles: `val_<map>.csv`, `test_<map>.csv` (one row per rule and eps), "
             "`val_summary.csv`, `test_summary.csv` (capture per map and the means).\n")
    with open(os.path.join(OUT, "SELECTED.md"), "w", newline="\n") as f:
        f.write("\n".join(L))
    print(f"selected {best[0]} eps {best[1]:g}: mean validation capture {cap:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
