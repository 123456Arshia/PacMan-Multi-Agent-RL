#!/usr/bin/env python3
"""Parse benchmark outputs and build REPORT tables for Task 2 (writes task2_tables.md)."""
import re, statistics as st, sys, os
D = os.path.dirname(os.path.abspath(__file__))


def parse(fn):
    rows = []
    if not os.path.exists(os.path.join(D, fn)):
        return rows
    for line in open(os.path.join(D, fn)):
        if "RESULT" not in line:
            continue
        kv = dict(re.findall(r"(\w+)=([^\s]+)", line))
        rows.append(kv)
    return rows


solo = parse("update_solo3.txt")
act = parse("act_solo.txt") + parse("act_repeat.txt")
reb = parse("rebuild.txt")
cont_all = parse("contention.txt") + parse("contention_extra.txt")
cont = [r for r in cont_all if r.get("what") == "update" and "proc" in r]
solo_chk = [r for r in cont_all if "proc" not in r]
actc = parse("act_contention.txt")
PARAMS = {"a": 180645, "b": 88389, "c": 812549}
NAME = {"a": "(a) CNN-proposed", "b": "(b) CNN-lite", "c": "(c) MLP"}

out = []
P = out.append


def upd(arch, layout, thr):
    v = [float(r["ms_mean"]) for r in solo if r["arch"] == arch and r["layout"] == layout and r["threads"] == str(thr)]
    return v


def cupd(arch, layout):
    return [float(r["ms_mean"]) for r in cont if r["arch"] == arch and r["layout"] == layout]


def actlist(arch, layout, thr, g):
    return [float(r["ms_per_joint_step"]) for r in act if r["arch"] == arch and r["layout"] == layout and r["threads"] == str(thr) and r["ghosts"] == str(g)]


def actms(arch, layout, thr, g):
    v = actlist(arch, layout, thr, g)
    return st.median(v) if v else None


P("## T2.1 Update cost, k=2, B=64 joint transitions (solo; median of 3 runs, each run's mean over >=200 timed updates; [min-max of run means])\n")
P("| network | params / net | layout | nets x samples per forward | 1 thread ms | 2 threads ms | 4 threads ms | 4-thread speed-up |")
P("|---|---|---|---|---|---|---|---|")
med = {}
for a in "abc":
    for l in ["shared", "indep"]:
        cells = []
        for t in [1, 2, 4]:
            v = upd(a, l, t)
            if v:
                med[(a, l, t)] = st.median(v)
                cells.append(f"{st.median(v):.2f} [{min(v):.2f}-{max(v):.2f}]")
            else:
                cells.append("-")
        sp = med.get((a, l, 1), 0) / med[(a, l, 4)] if (a, l, 4) in med else 0
        desc = "1 x 128" if l == "shared" else "2 x 64"
        lname = "SHARED/VDN" if l == "shared" else "INDEPENDENT"
        P(f"| {NAME[a]} | {PARAMS[a]:,} | {lname} | {desc} | " + " | ".join(cells) + f" | {sp:.2f}x |")
P("")

P("## T2.2 Four concurrent 1-thread processes (same config in all 4; (a): 5 repeats -> 20 process means, others: 2 repeats -> 8)\n")
P("| network | layout | solo 1-thread ms (median) | concurrent ms per process: median [min-max] | slowdown | aggregate updates/s (4 procs) |")
P("|---|---|---|---|---|---|")
cmed = {}
for a in "abc":
    for l in ["shared", "indep"]:
        v = cupd(a, l)
        if not v:
            continue
        cmed[(a, l)] = st.median(v)
        s = med[(a, l, 1)]
        P(f"| {NAME[a]} | {l} | {s:.2f} | {st.median(v):.2f} [{min(v):.2f}-{max(v):.2f}] | {st.median(v)/s:.2f}x | {4*1000/st.median(v):.1f} |")
P("")

if solo_chk:
    v = [float(r["ms_mean"]) for r in solo_chk if r["layout"] == "shared"]
    w = [float(r["ms_mean"]) for r in solo_chk if r["layout"] == "indep"]
    P(f"Solo 1-thread checks run between the contention repeats: (a) shared {', '.join(f'{x:.1f}' for x in v)} ms; (a) indep {', '.join(f'{x:.1f}' for x in w)} ms.\n")

P("## T2.3 Acting inference (no grad, forward + legal-masked argmax, ms per joint step)\n")
P("Median of 3 runs [min-max]. SHARED: one forward on [g,5,20,29]; INDEPENDENT: g forwards on [1,5,20,29] (one per ghost network).\n")
P("| network | layout | 2 ghosts, 1 thr | 4 ghosts, 1 thr | 2 ghosts, 4 thr | 4 ghosts, 4 thr |")
P("|---|---|---|---|---|---|")
for a in "abc":
    for l in ["shared", "indep"]:
        c = [actlist(a, l, 1, 2), actlist(a, l, 1, 4), actlist(a, l, 4, 2), actlist(a, l, 4, 4)]
        P(f"| {NAME[a]} | {l} | " + " | ".join("-" if not x else f"{st.median(x):.3f} [{min(x):.3f}-{max(x):.3f}]" for x in c) + " |")
if actc:
    v = [float(r["ms_per_joint_step"]) for r in actc if r["ghosts"] == "2"]
    v4 = [float(r["ms_per_joint_step"]) for r in actc if r["ghosts"] == "4"]
    P(f"\nUnder 4-process contention, (a) shared, 1 thread: 2 ghosts {min(v):.4f}-{max(v):.4f} ms, 4 ghosts {min(v4):.4f}-{max(v4):.4f} ms per joint step.")
P("")

if reb:
    P("## T2.4 Observation rebuild proxy (C++ fill of float tensors from compact entries, 1 thread)\n")
    P("| k | ms per batch (s_t and s_{t+1}, 64 x k observations each, + legal masks) |")
    P("|---|---|")
    for r in reb:
        P(f"| {r['k']} | {float(r['ms_per_batch']):.4f} |")
    P("")

# wall-time estimates
reb2 = float([r for r in reb if r["k"] == "2"][0]["ms_per_batch"]) if reb else 0.0
WARM = 5000
P("## T2.5 Wall-time ESTIMATES (hours) = updates x update_ms + joint_steps x act_ms + updates x rebuild_ms; environment stepping NOT included\n")
P(f"updates = (joint_steps - {WARM} warm-up) / f, f = 4 (1 update per 4 joint steps) or 1. Acting forward assumed on every joint step (upper bound; "
  "epsilon-random steps could skip it). rebuild_ms = %.3f (k=2 proxy). 'par4' = per-run time when 4 runs share the machine at 1 thread each "
  "(update time from the concurrent measurement; acting time = solo 1-thread value x the measured (a) acting slowdown under contention, if measured, else x1)." % reb2)
P("")
act_slow = 1.0
if actc:
    v = [float(r["ms_per_joint_step"]) for r in actc if r["ghosts"] == "2"]
    act_slow = st.median(v) / actms("a", "shared", 1, 2)
P(f"Measured acting slowdown under contention ((a) shared, 2 ghosts): x{act_slow:.2f}.\n")
P("| network | layout | mode | f | 100k | 200k | 300k |")
P("|---|---|---|---|---|---|---|")
for a in "abc":
    for l in ["shared", "indep"]:
        for mode in ["1thr", "4thr", "par4"]:
            if mode == "1thr":
                u = med.get((a, l, 1)); am = actms(a, l, 1, 2)
            elif mode == "4thr":
                u = med.get((a, l, 4)); am = actms(a, l, 1, 2)  # acting run at 1 thread (4-thread acting is erratic)
            else:
                u = cmed.get((a, l)); am = actms(a, l, 1, 2)
                am = am * act_slow if am else None
            if u is None or am is None:
                continue
            for f in [4, 1]:
                cells = []
                for N in [100000, 200000, 300000]:
                    nu = (N - WARM) / f
                    h = (nu * (u + reb2) + N * am) / 1000 / 3600
                    cells.append(f"{h:.2f}")
                P(f"| {NAME[a]} | {l} | {mode} | 1/{f} | " + " | ".join(cells) + " |")
P("")
P("For 'par4' the 4 runs finish together, so 4 seeds cost the per-run time shown; for '4thr' 4 seeds run sequentially cost 4x the value shown.\n")

txt = "\n".join(out)
open(os.path.join(D, "task2_tables.md"), "w").write(txt)
print(txt)
