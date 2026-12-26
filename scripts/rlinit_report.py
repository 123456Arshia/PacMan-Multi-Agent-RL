#!/usr/bin/env python3
"""Tables of the RL-initialisation experiment (results/rlinit/PROTOCOL.md), from the files
scripts/run_rlinit.sh writes. Only measured numbers and the fixed rules of the protocol.

  rlinit_report.py budget --out DIR --jobs FILE [--smoke] RUN_TXT...
        the budget rule on the measured speed (steps per second after the warm-up, the slowest
        of the processes that ran side by side) -> DIR/STAMP
  rlinit_report.py episodes --dir D --ref R --label L --ref-label RL --out CSV
        per map: episodes, captures, episodes identical to the reference (same outcome and same
        length for the same start), mean gamma^(T-1)
  rlinit_report.py gate --out DIR --registered CSV|-
        gate G0: the start network must play every benchmark episode as the imitation model
        -> DIR/GATE.txt; exit status 1 on a mismatch
  rlinit_report.py tables --out DIR --jobs FILE
        DIR/TABLES.md
  rlinit_report.py extend-check --out DIR
        the extension rule: allowed if the time left of the 12 h budget (counted from the STAMP
        date) is more than N / speed_min + 1 h -> DIR/EXTENSION.txt; exit status 1 if not

Standard library only.
"""
import argparse
import csv
import datetime
import glob
import hashlib
import math
import os
import re
import sys

GAMMA = 0.99
SNAP_RULE = [(24.0, 300000), (16.0, 200000), (8.0, 100000)]  # steps/s -> N
FZ_ARMS = ["ft_orfz_s0", "ft_tdfz_s0", "ft_mcfz_s0"]           # frozen body (cheap; always run)
WAVE2_AT_100K = ["ft_td_s1", "ft_hi_s0"] + FZ_ARMS              # wave 2 when N = 100,000
FT_ARMS = ["ft_td_s0", "ft_td_s1", "ft_mc_s0", "ft_or_s0", "ft_hi_s0", "ft_mc_s1"] + FZ_ARMS
BUDGET_H = 12.0          # the experiment budget (hours), counted from the STAMP date
EXTEND_MARGIN_H = 1.0    # evaluations, start-up and warm-up of the extension
ARM_NOTE = {
    "ft_mc_s1": "FT-MC, seed 1 (extension)",
    "scr_s1": "SCR, seed 1 (extension)",
    "ft_td_s0": "FT-TD: fine-tuning, 3-step Double DQN, lr 1e-4, seed 0 (main arm)",
    "ft_td_s1": "FT-TD, seed 1",
    "ft_mc_s0": "FT-MC: fine-tuning, real returns (nstep = H, no bootstrap)",
    "ft_or_s0": "FT-OR: fine-tuning, exact oracle targets (control)",
    "ft_orfz_s0": "FT-OR-FZ: FT-OR with the body (conv1, conv2, fc) frozen; only the heads learn (control)",
    "ft_tdfz_s0": "FT-TD-FZ: FT-TD with the body frozen",
    "ft_mcfz_s0": "FT-MC-FZ: FT-MC with the body frozen",
    "ft_hi_s0": "FT-HI: fine-tuning, 3-step, lr 3e-4",
    "scr_s0": "SCR: random init, the E3 recipe, same network and budget",
    "tandem_s0": "TANDEM: random init, all actions from the frozen imitation model",
}


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def kv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.startswith("#"):
                k, v = line.rstrip("\n").split("=", 1)
                out.setdefault(k, v)
    return out


def f3(x):
    return "-" if x is None or x != x else f"{x:.3f}"


def f4(x):
    return "-" if x is None or x != x else f"{x:.4f}"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def se(xs):
    xs = list(xs)
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) / math.sqrt(len(xs))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def job_arms(jobs):
    """[(arm, wave, warm-up)] in file order."""
    out = []
    for line in open(jobs):
        line = line.split("#", 1)[0].split()
        if len(line) >= 3:
            out.append((line[0], int(line[1]), int(line[2])))
    return out


# --------------------------------------------------------------------------------------------
# budget

def cmd_budget(a):
    speeds = []
    for p in a.runs:
        v = kv(p).get("update_phase_steps_per_second")
        if v is None or kv(p).get("status") != "OK":
            sys.exit(f"rlinit_report.py budget: {p} has no measured speed")
        speeds.append(float(v))
    slow = min(speeds)
    n = 0
    for lim, steps in SNAP_RULE:
        if slow >= lim:
            n = steps
            break
    arms = [x[0] for x in job_arms(a.jobs) if x[1] <= 2]  # wave 3 is the extension
    if n == 100000:
        arms = [x[0] for x in job_arms(a.jobs) if x[1] == 1 or x[0] in WAVE2_AT_100K]
    rule_n = n
    if a.smoke:
        n = 1200
    proto = os.path.join(a.out, "PROTOCOL.md")
    with open(os.path.join(a.out, "STAMP"), "w") as f:
        f.write("# Frozen before wave 1 (results/rlinit/PROTOCOL.md, budget rule). Not edited later.\n")
        f.write(f"date={datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}\n")
        f.write("speeds=" + " ".join(f"{s:.2f}" for s in speeds) +
                " (joint steps per second after the warm-up, 4 processes side by side)\n")
        f.write(f"speed_min={slow:.2f}\n")
        f.write(f"rule_N={rule_n}\n")
        f.write(f"N={n}\n")
        f.write("arms=" + " ".join(arms) + "\n" if n > 0 else "arms=\n")
        if a.smoke:
            f.write("smoke=1 (N is the smoke size, not the rule's)\n")
        if os.path.exists(proto):
            f.write(f"protocol_sha256={sha256(proto)}\n")
        f.write(f"git_head={a.git_head}\n")
        f.write(f"git_changed_paths={a.git_dirty} (uncommitted changes in the tree when the run started)\n")
        for p in a.hash:
            f.write(f"sha256 {p}={sha256(p)}\n")
    if n == 0:
        print(f"budget rule: {slow:.1f} steps/s is below 8: the experiment is not run (PROTOCOL, flag F1)")


# --------------------------------------------------------------------------------------------
# episodes

def episode_files(d, label):
    out = {}
    for p in glob.glob(os.path.join(d, label + ".*.P5.csv")):
        m = os.path.basename(p)[len(label) + 1:-len(".P5.csv")]
        out[m] = {r["start_id"]: (r["captured"], r["T"]) for r in rows(p)}
    return out


def cmd_episodes(a):
    mine, ref = episode_files(a.dir, a.label), episode_files(a.ref, a.ref_label)
    if not mine:
        sys.exit(f"rlinit_report.py episodes: no episode files of {a.label} in {a.dir}")
    with open(a.out + ".tmp", "w") as f:
        f.write("map,episodes,captures,same_as_ref,mean_disc,mean_T_captured\n")
        for m in sorted(mine):
            eps = mine[m]
            if m not in ref or set(ref[m]) != set(eps):
                sys.exit(f"rlinit_report.py episodes: reference episodes of map {m} missing or other starts")
            cap = [int(t) for c, t in eps.values() if c == "1"]
            same = sum(1 for k in eps if eps[k] == ref[m][k])
            disc = sum(GAMMA ** (t - 1) for t in cap) / len(eps)
            f.write(f"{m},{len(eps)},{len(cap)},{same},{disc:.6f},{mean(cap) if cap else 0:.4f}\n")
    os.replace(a.out + ".tmp", a.out)


# --------------------------------------------------------------------------------------------
# gate

MATCH_COLS = ["map", "opponent", "episodes", "captures", "timeouts", "rmst", "mean_T_captured",
              "onpolicy_steps", "onpolicy_forced", "onpolicy_valid", "onpolicy_lost"]


def cmd_gate(a):
    summ = rows(os.path.join(a.out, "curve", "init.0.summary.csv"))
    ref = rows(os.path.join(a.out, "curve", "ref.0.episodes.csv"))
    init = rows(os.path.join(a.out, "curve", "init.0.episodes.csv"))
    eps = sum(int(r["episodes"]) for r in summ)
    same = sum(int(r["same_as_ref"]) for r in summ)
    ok = bool(summ) and eps == same and len(ref) == len(init) == len(summ)
    # The aggregate rows of the start network equal the reference's too (on-policy counts).
    agg = len(ref) == len(init) and all(
        [x[c] for c in MATCH_COLS] == [y[c] for c in MATCH_COLS] for x, y in zip(ref, init))
    reg = "not checked"
    if a.registered != "-":
        r0 = rows(a.registered)
        reg = "yes" if len(r0) == len(ref) and all(
            [x[c] for c in MATCH_COLS] == [y[c] for c in MATCH_COLS] for x, y in zip(r0, ref)) else "no"
    passed = ok and agg and reg != "no"
    with open(os.path.join(a.out, "GATE.txt"), "w") as f:
        f.write("# Gate G0 (results/rlinit/PROTOCOL.md): the initialised, calibrated network before any update\n")
        f.write(f"gate={'pass' if passed else 'fail'}\n")
        f.write(f"maps={len(summ)}\nepisodes={eps}\nidentical_episodes={same}\n")
        f.write(f"aggregate_rows_equal={'yes' if agg else 'no'}\n")
        f.write(f"reference_equals_registered_m1_episodes={reg}\n")
        f.write(f"reference_catch={f4(mean(float(r['capture_rate']) for r in ref))}\n")
        f.write(f"start_network_catch={f4(mean(float(r['capture_rate']) for r in init))}\n")
    sys.exit(0 if passed else 1)


# --------------------------------------------------------------------------------------------
# tables

def curve_points(out, arm):
    """{x: {"catch": {map: rate}, "disc": {map: v}, "valid", "T", "same"}} for every evaluated
    snapshot of the arm (x = joint steps after the warm-up)."""
    pts = {}
    for p in glob.glob(os.path.join(out, "curve", arm + ".*.episodes.csv")):
        m = re.match(re.escape(arm) + r"\.(\d+)\.episodes\.csv$", os.path.basename(p))
        if not m:
            continue
        x = int(m.group(1))
        r = rows(p)
        s = rows(p.replace(".episodes.csv", ".summary.csv"))
        forced = sum(int(q["onpolicy_forced"]) for q in r)
        caps = sum(int(q["captures"]) for q in r)
        pts[x] = {
            "catch": {q["map"]: float(q["capture_rate"]) for q in r},
            "disc": {q["map"]: float(q["mean_disc"]) for q in s},
            "valid": sum(int(q["onpolicy_valid"]) for q in r) / forced if forced else float("nan"),
            "T": sum(float(q["mean_T_captured"]) * int(q["captures"]) for q in r) / caps if caps else float("nan"),
            "same": (sum(int(q["same_as_ref"]) for q in s) / sum(int(q["episodes"]) for q in s)) if s else float("nan"),
        }
    return pts


def diff(pt_list, ref, key="catch"):
    """Per-map difference of the mean over pt_list minus ref; returns (D, SE)."""
    maps = sorted(ref[key])
    d = [mean(p[key][m] for p in pt_list) - ref[key][m] for m in maps]
    return mean(d), se(d)


def sig_down(D, S, thr):
    return D <= -thr and D <= -2 * S


def verdict(pts, status):
    """The fixed reading rules (PROTOCOL 1.8). Returns a dict."""
    xs = sorted(pts)
    out = {"xs": xs}
    if len(xs) < 2:
        out["verdict"] = "not evaluated"
        return out
    ref = pts[xs[0]]
    diverged = status == "FAILED_divergence"
    # A diverged run: its last measured snapshot only (PROTOCOL section 8).
    last = [pts[x] for x in xs[-2:]] if len(xs) >= 3 and not diverged else [pts[xs[-1]]]
    D, S = diff(last, ref)
    start = mean(ref["catch"].values())
    final = mean(mean(p["catch"].values()) for p in last)
    out.update(D=D, SE=S, start=start, final=final)
    if diverged or sig_down(D, S, 0.02):
        v = "degrades"
    elif D >= 0.02 and D >= 2 * S:
        v = "improves"
    else:
        v = "no change"
    if v == "degrades" and final < 0.5 * start:
        v = "collapse"
    out["verdict"] = v
    out["degrades"] = v in ("degrades", "collapse")
    # Transient damage: an earlier single evaluation clearly below the start.
    lows = [(diff([pts[x]], ref)[0], x) for x in xs[1:-1] if sig_down(*diff([pts[x]], ref), 0.05)]
    if lows and not out["degrades"]:
        out["transient"] = min(lows)
    # Objective check: catch goes down while the discounted objective goes up.
    if all(p["disc"] for p in last) and ref["disc"]:
        Dd, Sd = diff(last, ref, "disc")
        out.update(Dd=Dd, SEd=Sd)
        if out["degrades"] and Dd > 0 and Dd >= 2 * Sd:
            out["objective"] = True
    out["learns"] = "learns" if final >= 0.25 else ("no learning" if final < 0.05 else "in between")
    return out


def family(m):
    return re.sub(r"_s\d+$", "", m)


def decision(V):
    """First match of the decision table (PROTOCOL 1.8). V: arm -> verdict dict or None."""
    def deg(a):
        return V.get(a) and V[a].get("degrades")

    def holds(a):
        return V.get(a) and "degrades" in V[a] and not V[a]["degrades"]

    mc, orc, hi, scr, tan = "ft_mc_s0", "ft_or_s0", "ft_hi_s0", "scr_s0", "tandem_s0"
    fz, tdfz, mcfz = FZ_ARMS
    # FT-TD as one arm (PROTOCOL section 8): with both seeds run, a verdict about FT-TD needs
    # both to agree ("holds" = neither degrades); if they disagree, FT-TD has no verdict and the
    # rules that read it do not match.
    td = "ft_td"
    a0, a1 = V.get("ft_td_s0"), V.get("ft_td_s1")
    if a0 and a1 and "degrades" in a0 and "degrades" in a1:
        if a0["degrades"] == a1["degrades"]:
            both = a0["verdict"] if a0["verdict"] == a1["verdict"] else (
                "degrades" if a0["degrades"] else "holds")
            V = dict(V, ft_td={"degrades": a0["degrades"], "verdict": both})
    elif a0 and "degrades" in a0 and not a1:
        V = dict(V, ft_td=a0)   # seed 1 not run (budget rule): seed 0 alone
    if deg(orc):
        if holds(fz):
            why = ("FT-OR-FZ (the same with the body frozen) holds: the policy moves because fitting the "
                   "value changes the shared body (the features of the policy). With the body frozen ")
            if deg(mcfz):
                why += "FT-MC-FZ degrades: the noise of the sparse sampled return (credit assignment)."
            elif holds(mcfz) and deg(tdfz):
                why += "FT-MC-FZ holds and FT-TD-FZ degrades: bootstrapping."
            elif holds(mcfz) and holds(tdfz):
                why += ("FT-MC-FZ and FT-TD-FZ hold too: with a fixed body none of the three targets "
                        "breaks the policy.")
            else:
                why += "the frozen-body arms give no further split (not all evaluated)."
        elif deg(fz):
            why = ("FT-OR-FZ degrades too: even with the body frozen the heads move the policy; the value "
                   "error is larger than the action gaps in Q.")
        else:
            why = "FT-OR-FZ has no verdict."
        return 1, ("FT-OR degrades: exact targets do not hold the policy. The cause is value "
                   "representation or optimisation. " + why +
                   " The other arms are not read as evidence about targets.")
    if holds(orc) and deg(mc):
        return 2, ("FT-OR holds, FT-MC degrades: the noise of the sparse sampled return (credit "
                   "assignment), not bootstrapping.")
    if holds(orc) and holds(mc) and deg(td):
        return 3, "FT-OR and FT-MC hold, FT-TD degrades: bootstrapping."
    if holds(td) and deg(hi):
        return 4, "FT-TD holds or improves, FT-HI degrades: step-size instability; the E3 learning rate is too rough."
    ft_run = [a for a in (td, mc, orc, hi) if V.get(a) and "degrades" in V[a]]
    td_open = a0 and "degrades" in a0 and not V.get(td)   # the FT-TD seeds disagree
    if ft_run and not td_open and all(holds(a) for a in ft_run) and V.get(scr) and V[scr].get("learns") == "no learning":
        t = V.get(tan)
        if t and t.get("learns") == "learns":
            extra = "TANDEM learns: exploration was the blocker."
        elif t and "learns" in t:
            extra = ("TANDEM does not learn (" + t["learns"] + "): value learning from sparse reward "
                     "fails even with good data (or the data covers too few non-expert actions).")
        else:
            extra = "TANDEM was not run."
        return 5, "All fine-tuning arms hold or improve and SCR shows no learning: RL can keep a good policy but cannot find it. " + extra
    if V.get(td) and V[td].get("verdict") == "improves":
        return 6, "FT-TD improves."
    if deg(mc) and holds(td):
        return 7, "FT-MC degrades and FT-TD does not: Monte Carlo variance."
    return 0, "No rule of the decision table matches; the verdicts above stand as they are."


def cmd_tables(a):
    out = a.out
    st = kv(os.path.join(out, "STAMP"))
    gate = kv(os.path.join(out, "GATE.txt"))
    kept = st.get("arms", "").split()
    ext = kv(os.path.join(out, "EXTENSION.txt")).get("extension", "").split()
    jobs = [x for x in job_arms(a.jobs) if x[1] <= 2]
    L = []
    w = L.append
    w("# RL fine-tuning from the imitation model: tables")
    w("")
    w("Generated by `scripts/rlinit_report.py tables`. Only measured numbers and the fixed rules of")
    w("`PROTOCOL.md`. Catch = catch rate vs P5 on the benchmark starts of the 24 training maps (mean")
    w("over maps). Steps are joint steps after the warm-up (steps with updates).")
    w("")
    w("## 1. Budget and gate")
    w("")
    w(f"* Speed: {st.get('speeds', '-')}; slowest {st.get('speed_min', '-')}.")
    w(f"* Budget rule: N = {st.get('N', '-')} steps with updates per arm. Arms run: {' '.join(kept) or '-'}.")
    dropped = [x[0] for x in jobs if x[0] not in kept]
    if dropped:
        w(f"* Arms not run (budget rule): {' '.join(dropped)}.")
    if ext:
        w(f"* Extension rule: {' '.join(ext)} were run after the final evaluation.")
        kept = kept + ext
    if st.get("smoke"):
        w("* **Smoke run**: tiny sizes, not the experiment.")
    w(f"* Gate G0: **{gate.get('gate', 'not run')}**. {gate.get('identical_episodes', '-')} of "
      f"{gate.get('episodes', '-')} benchmark episodes of the start network are identical to the "
      f"imitation model's ({gate.get('maps', '-')} maps). Reference episodes equal to the registered "
      f"M1 evaluation: {gate.get('reference_equals_registered_m1_episodes', '-')}. "
      f"Catch: reference {gate.get('reference_catch', '-')}, start network {gate.get('start_network_catch', '-')}.")
    w("")
    w("## 2. Calibration of the start values (no gradient step)")
    w("")
    w("| run | rows | episodes | mean return | beta (least squares) | beta used | clamped / rule | median logit gap g | explained variance fit / held-out | Q_tot min / max |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ["gate"] + [x for x in kept if x in FT_ARMS]:
        c = kv(os.path.join(out, "gate_calib.txt" if arm == "gate" else f"{arm}/calib.txt"))
        if not c:
            continue
        cl = "low" if c.get("clamped_lo") == "1" else "high" if c.get("clamped_hi") == "1" else "no"
        if c.get("beta_rule") == "floor":
            cl = "rule: 0.005 / g"
        if c.get("floor_forced") == "1":
            cl += ", floor (Q_tot range)"
        w(f"| {arm} | {c['rows']} | {c['episodes']} | {float(c['mean_G']):.3f} | {float(c['beta_ls']):.5f} | "
          f"{float(c['beta']):.5f} | {cl} | {float(c['gap_median']):.2f} | {float(c['r2_fit_used']):.3f} / "
          f"{float(c['r2_heldout_used']):.3f} | {float(c['qtot_min']):.2f} / {float(c['qtot_max']):.2f} |")
    td0 = rows(os.path.join(out, "td0", "td_log.csv"))
    tdv = [float(r["td_mean"]) for r in td0 if r["td_mean"]]
    if tdv:
        flag = mean(tdv) > 0.02
        w("")
        w(f"Diagnostic `td0` (FT-TD seed 0 with lr = 0, {len(tdv)} log rows): mean signed TD error "
          f"{mean(tdv):+.4f}, mean absolute {mean(float(r['td_abs_mean']) for r in td0 if r['td_abs_mean']):.4f}. "
          + ("**Flag: the start values are not consistent with the TD targets (above +0.02).**" if flag
             else "Not flagged (rule: above +0.02)."))
    else:
        flag = None
    w("")
    w("## 3. Training runs")
    w("")
    w("| arm | status | resumes | steps/s after warm-up | updates | last loss | fitted min / max (whole run) | captures in last 1000 training episodes |")
    w("|---|---|---|---|---|---|---|---|")
    status = {}
    for arm in kept:
        r = kv(os.path.join(out, arm, "run.txt"))
        t = [x for x in rows(os.path.join(out, arm, "train_log.csv")) if x["loss"]]
        status[arm] = r.get("status", "not run")
        if not r:
            w(f"| {arm} | not run | | | | | | |")
            continue
        fmin = min((float(x["fitted_min"]) for x in t), default=float("nan"))
        fmax = max((float(x["fitted_max"]) for x in t), default=float("nan"))
        w(f"| {arm} | {r.get('status')} | {r.get('resumes', '0')} | {float(r.get('update_phase_steps_per_second', 'nan')):.1f} | "
          f"{r.get('updates', '-')} | {f4(float(t[-1]['loss'])) if t else '-'} | {f3(fmin)} / {f3(fmax)} | "
          f"{t[-1]['captures_last1000'] if t else '-'} |")
    w("")
    w("## 4. Curves")
    w("")
    w("D = mean over maps of (catch - catch of the arm's own step-0 snapshot); SE = standard error")
    w("over the maps. Valid = joint actions in the oracle's optimal set among the decisions in forced")
    w("states of the policy's own episodes (pooled). Objective = mean gamma^(T-1) over all episodes")
    w("(0 for a timeout). Same = episodes identical to the imitation model's.")
    V = {}
    ref_pts = curve_points(out, "ref")
    for arm in kept:
        pts = curve_points(out, arm)
        V[arm] = verdict(pts, status.get(arm)) if pts else None
        w("")
        w(f"### {arm}: {ARM_NOTE.get(arm, '')}")
        w("")
        if not pts:
            w("Not evaluated.")
            continue
        w("| step | catch | D | SE | valid | mean T (caught) | objective | same |")
        w("|---|---|---|---|---|---|---|---|")
        xs = sorted(pts)
        for x in xs:
            p = pts[x]
            D, S = diff([p], pts[xs[0]]) if x != xs[0] else (0.0, float("nan"))
            w(f"| {x} | {f3(mean(p['catch'].values()))} | {D:+.3f} | {f3(S)} | {f3(p['valid'])} | "
              f"{'-' if p['T'] != p['T'] else format(p['T'], '.1f')} | {f3(mean(p['disc'].values()) if p['disc'] else None)} | {f3(p['same'])} |")
    if ref_pts:
        p = ref_pts[min(ref_pts)]
        w("")
        w(f"Reference REF (the imitation model itself): catch {f3(mean(p['catch'].values()))}, valid "
          f"{f3(p['valid'])}, mean T {p['T']:.1f}, objective {f3(mean(p['disc'].values()) if p['disc'] else None)}.")
    w("")
    w("## 5. Verdicts (fixed rules, mean of the last two evaluations; \"in this run\")")
    w("")
    w("A run that stopped with FAILED_divergence is read on its last snapshot only.")
    w("")
    w("| arm | start catch | final catch | D | SE | verdict | notes |")
    w("|---|---|---|---|---|---|---|")
    for arm in kept:
        v = V.get(arm)
        if not v or "D" not in v:
            w(f"| {arm} | - | - | - | - | not evaluated | |")
            continue
        notes = []
        if status.get(arm) == "FAILED_divergence":
            notes.append("run stopped: FAILED_divergence (counts as degrades)")
        if "transient" in v:
            notes.append(f"transient damage: lowest D {v['transient'][0]:+.3f} at step {v['transient'][1]}")
        if v.get("objective"):
            notes.append(f"objective rises ({v['Dd']:+.3f}, SE {v['SEd']:.3f}): RL follows its discounted objective (speed over certainty), not instability")
        elif "Dd" in v:
            notes.append(f"objective {v['Dd']:+.3f} (SE {v['SEd']:.3f})")
        if arm in ("scr_s0", "tandem_s0", "scr_s1"):
            notes.append(v["learns"] + " (rule: final catch >= 0.25 learns, < 0.05 no learning)")
        w(f"| {arm} | {f3(v['start'])} | {f3(v['final'])} | {v['D']:+.3f} | {f3(v['SE'])} | **{v['verdict']}** | {'; '.join(notes)} |")
    a0, a1 = V.get("ft_td_s0"), V.get("ft_td_s1")
    if a0 and a1 and "degrades" in a0 and "degrades" in a1:
        w("")
        agree = a0["degrades"] == a1["degrades"]
        w("FT-TD seeds: " + (f"both seeds agree ({a0['verdict']} / {a1['verdict']}); the decision table "
                             "reads FT-TD as one arm." if agree else
                             f"the seeds disagree ({a0['verdict']} / {a1['verdict']}): no claim about FT-TD "
                             "is made, and the rules of the decision table that read FT-TD do not match."))
    w("")
    w("## 6. Decision table (first match)")
    w("")
    rule, text = decision(V)
    w(f"Rule {rule}: {text}" if rule else text)
    if rule == 3 and flag:
        w("The start values were not TD-consistent (`td0` flag).")
    w("")
    w("## 7. Final catch by map family")
    w("")
    fams = sorted({family(m) for m in (ref_pts[min(ref_pts)]["catch"] if ref_pts else {})})
    if fams:
        w("| arm | " + " | ".join(fams) + " |")
        w("|---|" + "---|" * len(fams))
        p = ref_pts[min(ref_pts)]
        w("| REF | " + " | ".join(f3(mean(v for m, v in p["catch"].items() if family(m) == f)) for f in fams) + " |")
        for arm in kept:
            pts = curve_points(out, arm)
            if len(pts) < 2:
                continue
            xs = sorted(pts)
            last = [pts[x] for x in xs[-2:]] if len(xs) >= 3 else [pts[xs[-1]]]
            w(f"| {arm} | " + " | ".join(
                f3(mean(mean(q["catch"][m] for q in last) for m in last[0]["catch"] if family(m) == f))
                for f in fams) + " |")
    w("")
    w("## 8. Validation maps (one evaluation, descriptive only)")
    w("")
    w("| policy | catch | valid |")
    w("|---|---|---|")
    for arm in ["ref"] + kept:
        r = rows(os.path.join(out, "val", arm + ".episodes.csv"))
        if not r:
            if arm in ext:
                w(f"| {arm} | not evaluated (extension arm; PROTOCOL section 7) | |")
            continue
        forced = sum(int(q["onpolicy_forced"]) for q in r)
        w(f"| {arm} | {f3(mean(float(q['capture_rate']) for q in r))} | "
          f"{f3(sum(int(q['onpolicy_valid']) for q in r) / forced if forced else None)} |")
    w("")
    with open(os.path.join(out, "TABLES.md"), "w") as f:
        f.write("\n".join(L))


def cmd_extend_check(a):
    st = kv(os.path.join(a.out, "STAMP"))
    t0 = datetime.datetime.strptime(st["date"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    now = datetime.datetime.now(datetime.timezone.utc)
    elapsed = (now - t0).total_seconds() / 3600
    need = int(st["N"]) / float(st["speed_min"]) / 3600 + EXTEND_MARGIN_H
    left = BUDGET_H - elapsed
    ok = left > need
    msg = (f"extension rule: {elapsed:.2f} h since the STAMP date, {left:.2f} h of {BUDGET_H:.0f} h left, "
           f"needed {need:.2f} h (N / speed_min + {EXTEND_MARGIN_H:.1f} h): "
           + ("allowed" if ok else "not allowed"))
    print(msg)
    if ok:
        with open(os.path.join(a.out, "EXTENSION.txt"), "w") as f:
            f.write("extension=ft_mc_s1 scr_s1\n")
            f.write(f"check={now.strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}\n")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("budget")
    b.add_argument("--out", required=True)
    b.add_argument("--jobs", required=True)
    b.add_argument("--smoke", action="store_true")
    b.add_argument("--git-head", default="unknown")
    b.add_argument("--git-dirty", default="unknown")
    b.add_argument("--hash", nargs="*", default=[])
    b.add_argument("runs", nargs="+")
    e = sub.add_parser("episodes")
    for k in ("--dir", "--ref", "--label", "--ref-label", "--out"):
        e.add_argument(k, required=True)
    g = sub.add_parser("gate")
    g.add_argument("--out", required=True)
    g.add_argument("--registered", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--out", required=True)
    t.add_argument("--jobs", required=True)
    x = sub.add_parser("extend-check")
    x.add_argument("--out", required=True)
    a = ap.parse_args()
    {"budget": cmd_budget, "episodes": cmd_episodes, "gate": cmd_gate, "tables": cmd_tables,
     "extend-check": cmd_extend_check}[a.cmd](a)


if __name__ == "__main__":
    main()
