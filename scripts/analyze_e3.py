#!/usr/bin/env python3
"""Statistics for E3 (results/e3/PROTOCOL.md sections 5-6). Reads the output of scripts/eval_e3.py and
writes <dir>/REPORT_STATS.md and <dir>/analysis.csv.

Unit of inference: the training seed. Per policy, the headline is the unweighted mean capture rate over
the 17 feasible test maps vs P5 at the validated eps (vendored_wrap, infeasible for P5, is reported
alone). Arm means get a 95% BCa bootstrap interval over seeds (exact bootstrap distribution when
n^n <= 50,000, else Monte Carlo; percentile if BCa degenerates) and a Student-t interval.

Hypothesis family (Holm, 9 tests, primary p-value from t-tests; bootstrap and exact permutation p-values
printed alongside; a test whose seed-level differences have zero variance has no t statistic and enters
Holm with its exact permutation p instead):
  (a) each arm vs G4 eps 0 (one-sample t on seed differences from the fixed G4 headline);
  (b) VDN vs Shared, VDN vs Independent, Shared vs Independent (Welch);
  (c) each E3 arm vs the same arm in E1 on the 15 feasible maps other than loops_a / loops_a_wrap (Welch).
Everything else (groups, per map, P3, eps 0, contrasts, cooperation) is descriptive. Every E1 aggregate
(15-map mean, group means without loops_a / loops_a_wrap, P3, learned-seed count, cooperation) excludes
E1's training map loops_a and its copy loops_a_wrap; per-map rows of those two maps are labelled.
Minimum detectable differences are printed unadjusted AND at the first Holm step (alpha / m); the MDD
needed by a given test lies between the two.

Missing runs, partial units (--limit) and missing maps are reported, never imputed: means are then over
what exists and are marked.

Standard library only. Deterministic (random.Random(20261110)).

Usage: python3 -I scripts/analyze_e3.py [--dir results/e3] [--boot 20000]
"""
import argparse
import csv
import itertools
import math
import os
import random
from statistics import NormalDist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["vdn", "shared", "independent"]
ARM_NAME = {"vdn": "VDN", "shared": "Shared DQN", "independent": "Independent DQN"}
EXPECTED_SEEDS = [0, 1, 2, 3]
GROUPS = {
    "in_family": ["maze_b_s3001", "maze_nb_s3001", "rooms_b_s3001", "rooms_nb_s3001", "open_b_s3001",
                  "open_nb_s3001"],
    "handcrafted": ["loops_a", "loops_b", "branch_a", "vendored", "arena_pillars", "choke_rooms"],
    "borderless": ["loops_a_wrap", "loops_b_wrap", "branch_a_wrap", "arena_pillars_wrap", "choke_rooms_wrap"],
}
INFEASIBLE = "vendored_wrap"
ALL_MAPS = GROUPS["in_family"] + GROUPS["handcrafted"] + GROUPS["borderless"] + [INFEASIBLE]
FEASIBLE = GROUPS["in_family"] + GROUPS["handcrafted"] + GROUPS["borderless"]
E1_EXCLUDED = ["loops_a", "loops_a_wrap"]
E1CMP = [m for m in FEASIBLE if m not in E1_EXCLUDED]
# E1 group sets: the E1 training map and its borderless copy removed (PROTOCOL 6).
E1_GROUPS = {g: [m for m in ms if m not in E1_EXCLUDED] for g, ms in GROUPS.items()}
E1_TAG = "excl. loops_a/_wrap"
BORDERED = [m for m in GROUPS["in_family"] if "_b_s" in m] + GROUPS["handcrafted"]
BORDERLESS = [m for m in FEASIBLE if m not in BORDERED]
PAIRS = [(m, m + "_wrap") for m in GROUPS["handcrafted"] if m != "vendored"]
LEARNED_MARGIN = 0.05
MIN_EFFECT = 0.05
ALPHA = 0.05
N = NormalDist()


# ---------------------------------------------------------------------------------------------
# Statistics (standard library)


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def sd(x):
    if len(x) < 2:
        return float("nan")
    m = mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def quantile(sorted_vals, q):
    """Linear interpolation between order statistics (numpy's default)."""
    n = len(sorted_vals)
    h = (n - 1) * q
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def boot_means(x, rng, B):
    """Bootstrap distribution of the mean: exact (all n^n resamples) when n^n <= 50,000, else B draws."""
    n = len(x)
    if n ** n <= 50000:
        return sorted(sum(x[i] for i in idx) / n for idx in itertools.product(range(n), repeat=n)), "exact"
    return sorted(sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)), f"MC B={B}"


def bca(x, rng, B):
    """95% BCa interval for the mean; percentile when BCa degenerates. Returns (lo, hi, method)."""
    if len(x) < 2:
        return float("nan"), float("nan"), "n<2"
    theta = mean(x)
    boots, how = boot_means(x, rng, B)
    if boots[0] == boots[-1]:
        return theta, theta, "degenerate (all seeds equal)"
    pct = (quantile(boots, 0.025), quantile(boots, 0.975), f"percentile ({how})")
    below = sum(b < theta for b in boots) + 0.5 * sum(b == theta for b in boots)
    p0 = min(max(below / len(boots), 1e-6), 1 - 1e-6)
    z0 = N.inv_cdf(p0)
    jack = [mean(x[:i] + x[i + 1:]) for i in range(len(x))]
    jm = mean(jack)
    d = [jm - j for j in jack]
    s2 = sum(v * v for v in d)
    if s2 == 0:
        return pct
    acc = sum(v ** 3 for v in d) / (6.0 * s2 ** 1.5)
    out = []
    for q in (0.025, 0.975):
        z = N.inv_cdf(q)
        den = 1 - acc * (z0 + z)
        if den <= 0:
            return pct
        adj = N.cdf(z0 + (z0 + z) / den)
        if not 0.001 <= adj <= 0.999:
            return pct
        out.append(quantile(boots, adj))
    return out[0], out[1], f"BCa ({how})"


def _betacf(a, b, x):
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betai(a, b, x):
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    bt = math.exp(lbt)
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * betai(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(q, df):
    lo, hi = -1e4, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_interval(x):
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    h = t_ppf(0.975, n - 1) * sd(x) / math.sqrt(n)
    return mean(x) - h, mean(x) + h


def boot_diff(x, y, rng, B):
    """Sorted bootstrap distribution of mean(x) - mean(y), groups resampled independently
    (exact when (n1^n1)(n2^n2) <= 70,000)."""
    if not y:
        bx, _ = boot_means(x, rng, B)
        return bx
    nx, ny = len(x), len(y)
    if nx ** nx * ny ** ny <= 70000:
        bx, _ = boot_means(x, rng, B)
        by, _ = boot_means(y, rng, B)
        return sorted(a - b for a in bx for b in by)
    return sorted(sum(x[rng.randrange(nx)] for _ in range(nx)) / nx
                  - sum(y[rng.randrange(ny)] for _ in range(ny)) / ny for _ in range(B))


def perm_p(x, y, rng, cap=200000):
    """Two-sided exact permutation p. One-sample (y None): sign flips of x. Two-sample: relabellings."""
    if y is None:
        obs = abs(mean(x))
        tot = hit = 0
        for signs in itertools.product((1, -1), repeat=len(x)):
            tot += 1
            hit += abs(mean([s * v for s, v in zip(signs, x)])) >= obs - 1e-12
        return hit / tot, tot
    pooled, n1 = x + y, len(x)
    obs = abs(mean(x) - mean(y))
    if math.comb(len(pooled), n1) <= cap:
        tot = hit = 0
        for idx in itertools.combinations(range(len(pooled)), n1):
            s = set(idx)
            a = [pooled[i] for i in idx]
            b = [pooled[i] for i in range(len(pooled)) if i not in s]
            tot += 1
            hit += abs(mean(a) - mean(b)) >= obs - 1e-12
        return hit / tot, tot
    hit = 0
    for _ in range(cap):
        p = pooled[:]
        rng.shuffle(p)
        hit += abs(mean(p[:n1]) - mean(p[n1:])) >= obs - 1e-12
    return (hit + 1) / (cap + 1), cap


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def compare(x, y, base, rng, B):
    """x vs y (two-sample Welch) or x vs fixed base (one-sample). Returns a dict of statistics.
    Zero variance of the seed-level values (se = 0): the t statistic is undefined, so p_t, the t interval and
    the t-based MDDs are None and 'degenerate' is set; the decision then uses the exact permutation p."""
    out = dict(n1=len(x), n2=len(y) if y is not None else 0)
    if y is None:
        dvals = [v - base for v in x]
        n = len(dvals)
        out["diff"] = mean(dvals)
        if n < 2:
            return out
        s = sd(dvals)
        se, df = s / math.sqrt(n), n - 1
        bd = boot_diff(dvals, [], rng, B)
        out["p_perm"], out["n_perm"] = perm_p(dvals, None, rng)
        out["mdd_plan"] = 2.97 * s * math.sqrt(1.0 / n)
    else:
        if len(x) < 2 or len(y) < 2:
            out["diff"] = mean(x) - mean(y) if x and y else float("nan")
            return out
        out["diff"] = mean(x) - mean(y)
        v1, v2 = sd(x) ** 2 / len(x), sd(y) ** 2 / len(y)
        se = math.sqrt(v1 + v2)
        df = (v1 + v2) ** 2 / ((v1 ** 2 / (len(x) - 1) if v1 else 0) + (v2 ** 2 / (len(y) - 1) if v2 else 0)) \
            if se > 0 else float(len(x) + len(y) - 2)
        bd = boot_diff(x, y, rng, B)
        out["p_perm"], out["n_perm"] = perm_p(x, y, rng)
        pooled = math.sqrt((sd(x) ** 2 + sd(y) ** 2) / 2)
        out["mdd_plan"] = 2.97 * pooled * math.sqrt(2.0 / min(len(x), len(y)))
    out["boot_lo"], out["boot_hi"] = quantile(bd, 0.025), quantile(bd, 0.975)
    out["p_boot"] = min(1.0, 2.0 * min(sum(b <= 0 for b in bd), sum(b >= 0 for b in bd)) / len(bd))
    out["df"], out["se"] = df, se
    out["degenerate"] = se <= 0
    if se > 0:
        tq = t_ppf(1 - ALPHA / 2, df)
        out["t_lo"], out["t_hi"] = out["diff"] - tq * se, out["diff"] + tq * se
        out["p_t"] = 2.0 * (1.0 - t_cdf(abs(out["diff"]) / se, df))
        out["mdd_t"] = (tq + t_ppf(0.80, df)) * se
    else:
        out["t_lo"] = out["t_hi"] = out["p_t"] = out["mdd_t"] = out["mdd_plan"] = None
    # p entering Holm: the t-test, or the exact permutation p when the t statistic is undefined.
    out["p_dec"] = out["p_t"] if se > 0 else out["p_perm"]
    return out


def mdd_t_at(s, alpha):
    """t-based MDD (80% power) of a computed comparison at two-sided level alpha; None if degenerate."""
    if s.get("degenerate") or s.get("se") is None:
        return None
    return (t_ppf(1 - alpha / 2, s["df"]) + t_ppf(0.80, s["df"])) * s["se"]


# ---------------------------------------------------------------------------------------------
# Formatting


def f3(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def fs(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.3f}"


def fp(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.3f}" if x >= 0.001 else "<0.001")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ---------------------------------------------------------------------------------------------


class Data:
    def __init__(self, d):
        self.dir = d
        self.rows = []
        p = os.path.join(d, "eval_summary.csv")
        if os.path.exists(p):
            with open(p) as f:
                self.rows = list(csv.DictReader(f))
        self.idx = {}
        self.meta = {}
        for r in self.rows:
            self.meta.setdefault(r["policy"], (r["kind"], r["arm"], r["seed"]))
            if r["phase"] != "test":
                continue
            key = (r["policy"], r["map"], r["opp"])
            self.idx.setdefault(key, []).append(r)
        self.sel = self._read("selection.csv")
        self.epsel = self._read("eps_selection.csv")
        self.manifest = {}
        mp = os.path.join(d, "manifest.txt")
        if os.path.exists(mp):
            with open(mp) as f:
                for l in f:
                    if "=" in l and not l.startswith("#"):
                        k, v = l.rstrip("\n").split("=", 1)
                        self.manifest.setdefault(k, v)
        self.starts_seen = sorted({int(r["starts"]) for r in self.rows if r["phase"] == "test"})

    def _read(self, name):
        p = os.path.join(self.dir, name)
        if not os.path.exists(p):
            return []
        with open(p) as f:
            return list(csv.DictReader(f))

    def row(self, pol, mp, opp="P5", mode="val"):
        for r in self.idx.get((pol, mp, opp), []):
            if mode == "val" and r["is_validated"] == "1":
                return r
            if mode == "eps0" and abs(float(r["eps"])) < 1e-12:
                return r
        return None

    def rate(self, pol, mp, opp="P5", mode="val"):
        r = self.row(pol, mp, opp, mode)
        return float(r["capture_rate"]) if r else None

    def pmean(self, pol, maps, opp="P5", mode="val"):
        """(mean over the available maps, k available, n wanted)."""
        v = [self.rate(pol, m, opp, mode) for m in maps]
        v = [x for x in v if x is not None]
        return (mean(v) if v else None), len(v), len(maps)

    def policies(self, kind, arm=None):
        out = [(int(s) if str(s).isdigit() else s, p) for p, (k, a, s) in self.meta.items()
               if k == kind and (arm is None or a == arm)]
        return [p for _, p in sorted(out, key=lambda t: (str(type(t[0])), t[0]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e3")
    ap.add_argument("--boot", type=int, default=20000)
    a = ap.parse_args()
    D = a.dir if os.path.isabs(a.dir) else os.path.join(ROOT, a.dir)
    rng = random.Random(20261110)
    data = Data(D)
    L, out = [], []
    warn = []

    L.append("# E3 results: multi-map training, held-out test maps\n")
    shown = os.path.relpath(D, ROOT)
    shown = D if shown.startswith("..") else shown
    L.append(f"Generated by `scripts/analyze_e3.py` from `{shown}/` (written by `scripts/eval_e3.py`). "
             "Protocol: `results/e3/PROTOCOL.md` (fixed before any test result). Unit of inference: the training seed. "
             "Headline = mean capture over the 17 feasible test maps vs P5 at the validated eps; `vendored_wrap` "
             "(infeasible) is reported alone.\n")
    if not data.rows:
        L.append("**No evaluation data found** (`eval_summary.csv` missing or empty). Run `scripts/eval_e3.py` first.")
        write(D, L, out)
        return
    partial = data.manifest.get("partial") == "yes" or any(s != 500 for s in data.starts_seen)
    if partial:
        warn.append(f"**PARTIAL EVALUATION** (smoke test): limit={data.manifest.get('limit', '?')}, "
                    f"provisional eps={data.manifest.get('provisional_eps', '?')}, "
                    f"test start counts seen={data.starts_seen}. Numbers below are NOT results.")
    um = data.manifest.get("units_missing")
    if um and um != "0":
        warn.append(f"{um} of {data.manifest.get('units_expected', '?')} evaluation units are missing "
                    "(per policy: `manifest.txt`, lines `missing_units_of`); affected per-seed means are excluded "
                    "and listed under 'Incomplete per-policy means'.")
    for opp in ("P5", "P3"):
        if not any(r["opp"] == opp and r["phase"] == "test" for r in data.rows):
            warn.append(f"No test rows vs {opp}: every {opp} section below is empty.")
    prov = [r["policy"] for r in data.epsel if r.get("status", "").startswith("provisional")]
    if prov:
        warn.append("Eps chosen on a subset of the validation maps (provisional, smoke test only): " + ", ".join(prov))

    # E3 runs present / missing
    e3 = {arm: data.policies("learned", arm) for arm in ARMS}
    sel_by = {r["run"]: r for r in data.sel}
    missing = [f"{arm}_s{s}" for arm in ARMS for s in EXPECTED_SEEDS if f"{arm}_s{s}" not in e3[arm]]
    if missing:
        warn.append(f"E3 runs without evaluation data ({len(missing)} of {len(ARMS) * len(EXPECTED_SEEDS)}): "
                    + ", ".join(missing) + ". Arm statistics use the seeds that exist.")
    unfinished = [r["run"] for r in data.sel if r.get("status") == "RUNNING"]
    if unfinished:
        warn.append("Runs selected while still RUNNING (smoke test only): " + ", ".join(unfinished))
    failed = [f"{r['run']} ({r['status']})" for r in data.sel if r.get("status") not in ("OK", "RUNNING")]
    if failed:
        warn.append("Failed / crashed runs, kept in every aggregate (PROTOCOL 1): " + ", ".join(failed))
    if warn:
        L.append("## Data status\n")
        L += ["- " + w for w in warn]
        L.append("")

    # In a complete evaluation a per-seed mean over a map set counts only if every map of the set exists
    # (a failed unit must not silently shrink a mean); a partial (smoke) evaluation uses what exists.
    strict = not partial
    incomplete = set()

    def headline(pol, maps=FEASIBLE, opp="P5", mode="val"):
        m, k, n = data.pmean(pol, maps, opp, mode)
        if strict and m is not None and k < n:
            incomplete.add(f"{pol} ({opp}, {mode}, {k}/{n} maps)")
            return None, k, n
        return m, k, n

    def cell(m, k, n):
        return "-" if m is None else (f"{m:.3f}" if k == n else f"{m:.3f}* ({k}/{n})")

    # References
    g4 = "G4_eps0" if "G4_eps0" in data.meta else None
    g4_head = headline(g4) if g4 else (None, 0, len(FEASIBLE))
    unt = data.policies("untrained")
    unt_head = {u: headline(u) for u in unt}
    unt_vals = [v[0] for v in unt_head.values() if v[0] is not None]
    thr = (max(unt_vals) + LEARNED_MARGIN) if unt_vals else None
    unt15 = [v for v in (headline(u, E1CMP)[0] for u in unt) if v is not None]
    thr15 = (max(unt15) + LEARNED_MARGIN) if unt15 else None
    e1 = {arm: data.policies("e1", arm) for arm in ARMS}

    # Selection
    L.append("## Checkpoint and eps selection (validation only)\n")
    rows = []
    for arm in ARMS:
        for s in EXPECTED_SEEDS:
            r = sel_by.get(f"{arm}_s{s}")
            if r:
                rows.append([r["run"], r["status"], r["joint_step"], f3(float(r["val_capture"])), f3(float(r["val_rmst"])),
                             r["snapshots_considered"], r.get("validated_eps") or "-",
                             r.get("val_capture_at_validated_eps") or "-", r.get("val_reproduced") or "-"])
            else:
                rows.append([f"{arm}_s{s}", "missing", "-", "-", "-", "-", "-", "-", "-"])
    L += table(["Run", "Status", "Selected step", "Val capture (eps 0)", "Val RMST", "Snapshots", "Validated eps",
                "Val capture at that eps", "Val reproduced"], rows)
    other = [r for r in data.epsel if r["kind"] != "learned"]
    if other:
        L.append("\nOther policies: " + "; ".join(f"{r['policy']} eps {r['validated_eps'] or '-'} ({r['source']})"
                                                  for r in other) + ".")
    L.append("")

    # Per run headline
    L.append("## Per run (vs P5)\n")
    L.append(f"'Learned' = headline > max untrained headline + {LEARNED_MARGIN} "
             f"(threshold {f3(thr)}; PROTOCOL 5). `*` = mean over the maps that exist (k/n).\n")
    rows = []
    run_vals = {}
    for arm in ARMS:
        for pol in e3[arm]:
            h = headline(pol)
            h0 = headline(pol, mode="eps0")
            gs = [headline(pol, GROUPS[g]) for g in ("in_family", "handcrafted", "borderless")]
            vw = data.rate(pol, INFEASIBLE)
            learned = "-" if (thr is None or h[0] is None) else ("yes" if h[0] > thr else "no")
            beats = "-" if (g4_head[0] is None or h[0] is None) else ("yes" if h[0] > g4_head[0] else "no")
            run_vals[pol] = h[0]
            rows.append([pol, cell(*h), cell(*h0)] + [cell(*g) for g in gs] + [f3(vw), learned, beats])
            out.append(dict(item="run_headline", policy=pol, arm=arm, mean=h[0], maps=h[1], eps0=h0[0]))
    L += table(["Run", "Headline (validated eps)", "Headline (eps 0)", "in_family", "handcrafted", "borderless",
                "vendored_wrap (descr.)", "Learned", "> G4"], rows)
    L.append("")

    # Arm summary
    L.append("## Arms (vs P5, validated eps)\n")
    rows = []
    arm_x = {}
    for arm in ARMS:
        x = [run_vals[p] for p in e3[arm] if run_vals.get(p) is not None]
        arm_x[arm] = x
        if not x:
            rows.append([ARM_NAME[arm], 0] + ["-"] * 6)
            continue
        lo, hi, how = bca(x, rng, a.boot)
        tlo, thi = t_interval(x)
        rmst = [mean([float(data.row(p, m)["rmst"]) for m in FEASIBLE if data.row(p, m)]) for p in e3[arm]]
        nl = sum(v > thr for v in x) if thr is not None else None
        rows.append([ARM_NAME[arm], len(x), ", ".join(f"{v:.3f}" for v in x), f"{mean(x):.3f} [{f3(lo)}, {f3(hi)}] {how}",
                     f"[{f3(tlo)}, {f3(thi)}]", f3(sd(x)), "-" if nl is None else f"{nl}/{len(x)}",
                     f3(mean([v for v in rmst if not math.isnan(v)]) if rmst else None)])
        out.append(dict(item="arm_headline", arm=arm, mean=mean(x), lo=lo, hi=hi, method=how, t_lo=tlo, t_hi=thi,
                        sd=sd(x), n=len(x), learned=nl))
    L += table(["Arm", "Seeds", "Headline per seed", "Mean [95% CI]", "95% t interval", "SD", "Learned", "Mean RMST"], rows)
    L.append("")

    # References
    L.append("## Reference policies (vs P5)\n")
    rows = []
    if g4:
        h = g4_head
        se = math.sqrt(sum(r * (1 - r) / 500 for r in [data.rate(g4, m) for m in FEASIBLE] if r is not None)) / max(1, h[1])
        src = sorted({r["source"] for r in data.rows if r["policy"] == g4 and r["phase"] == "test" and r["opp"] == "P5"})
        rows.append([f"G4 eps 0 (source: {', '.join(src)}; binomial SE of headline {se:.4f})", cell(*h), cell(*h)]
                    + [cell(*headline(g4, GROUPS[g])) for g in ("in_family", "handcrafted", "borderless")]
                    + [f3(data.rate(g4, INFEASIBLE))])
    for u in unt:
        rows.append([u, cell(*unt_head[u]), cell(*headline(u, mode="eps0"))]
                    + [cell(*headline(u, GROUPS[g])) for g in ("in_family", "handcrafted", "borderless")]
                    + [f3(data.rate(u, INFEASIBLE))])
    L += table(["Policy", "Headline (validated eps)", "Headline (eps 0)", "in_family", "handcrafted", "borderless",
                "vendored_wrap"], rows)
    L.append("")
    if any(e1[arm] for arm in ARMS):
        L.append(f"E1 models, **{E1_TAG}** (E1's training map and its copy; PROTOCOL 6): 15-map mean, handcrafted "
                 f"over {len(E1_GROUPS['handcrafted'])} maps, borderless over {len(E1_GROUPS['borderless'])} maps. "
                 "The E3 arms on the same 15 maps are in the loops_a section below.\n")
        rows = []
        clean = lambda v: [x for x in v if x is not None]
        for arm in ARMS:
            if not e1[arm]:
                continue
            hv = clean([headline(p, E1CMP)[0] for p in e1[arm]])
            hv0 = clean([headline(p, E1CMP, mode="eps0")[0] for p in e1[arm]])
            gv = [clean([headline(p, E1_GROUPS[g])[0] for p in e1[arm]]) for g in ("in_family", "handcrafted", "borderless")]
            vw = clean([data.rate(p, INFEASIBLE) for p in e1[arm]])
            rows.append([f"E1 {ARM_NAME[arm]} (mean of {len(hv)} seeds)", f3(mean(hv) if hv else None),
                         f3(mean(hv0) if hv0 else None)] + [f3(mean(g) if g else None) for g in gv]
                        + [f3(mean(vw) if vw else None)])
        L += table(["Policy", "15-map mean (validated eps)", "15-map mean (eps 0)", "in_family",
                    "handcrafted (5, no loops_a)", "borderless (4, no loops_a_wrap)", "vendored_wrap"], rows)
    L.append("")

    # Hypothesis family
    L.append("## Tests (one Holm family; PROTOCOL 6)\n")
    fam = []
    if g4_head[0] is not None:
        for arm in ARMS:
            if arm_x[arm]:
                fam.append((f"(a) {ARM_NAME[arm]} vs G4 eps 0", compare(arm_x[arm], None, g4_head[0], rng, a.boot)))
    for x_arm, y_arm in (("vdn", "shared"), ("vdn", "independent"), ("shared", "independent")):
        if arm_x[x_arm] and arm_x[y_arm]:
            fam.append((f"(b) {ARM_NAME[x_arm]} vs {ARM_NAME[y_arm]}", compare(arm_x[x_arm], arm_x[y_arm], None, rng, a.boot)))
    e3_15 = {arm: [v for v in (headline(p, E1CMP)[0] for p in e3[arm]) if v is not None] for arm in ARMS}
    e1_15 = {arm: [v for v in (headline(p, E1CMP)[0] for p in e1[arm]) if v is not None] for arm in ARMS}
    for arm in ARMS:
        if e3_15[arm] and e1_15[arm]:
            fam.append((f"(c) {ARM_NAME[arm]}: E3 vs E1 (15 maps)", compare(e3_15[arm], e1_15[arm], None, rng, a.boot)))
    testable = [i for i, (_, s) in enumerate(fam) if "p_dec" in s]
    m_fam = len(testable)
    adj = holm([fam[i][1]["p_dec"] for i in testable])
    adj_perm = holm([fam[i][1]["p_perm"] for i in testable])
    for i, pa, pp in zip(testable, adj, adj_perm):
        fam[i][1]["p_holm"], fam[i][1]["p_perm_holm"] = pa, pp
        fam[i][1]["mdd_t_holm1"] = mdd_t_at(fam[i][1], ALPHA / m_fam)
    if m_fam < 9:
        L.append(f"Only {m_fam} of the 9 planned tests could be computed (missing runs or references); "
                 f"Holm uses m = {m_fam}.\n")
    rows = []
    for name, s in fam:
        if "p_dec" not in s:
            rows.append([name, f"{s.get('n1')} vs {s.get('n2') or 'fixed'}", fs(s.get("diff"))] + ["-"] * 10
                        + ["not testable (n < 2)"])
            continue
        detected = s["p_holm"] < ALPHA and abs(s["diff"]) >= MIN_EFFECT
        fragile = detected and s["p_perm_holm"] >= ALPHA
        if s["degenerate"]:
            verdict = ("difference detected" if detected else "no detectable difference") + \
                " (degenerate: zero variance, t undefined, decided on the exact permutation p)"
        else:
            verdict = ("difference detected" + (" (fragile: Holm-adjusted permutation p >= 0.05)" if fragile else "")) \
                if detected else "no detectable difference"
        rows.append([name, f"{s['n1']} vs {s['n2'] or 'fixed'}", fs(s["diff"]),
                     f"[{fs(s['boot_lo'])}, {fs(s['boot_hi'])}]",
                     "n/a" if s["degenerate"] else f"[{fs(s['t_lo'])}, {fs(s['t_hi'])}]",
                     "n/a (zero var.)" if s["degenerate"] else fp(s["p_t"]), fp(s["p_holm"]), fp(s["p_boot"]),
                     f"{fp(s['p_perm'])} ({s['n_perm']})", fp(s["p_perm_holm"]),
                     "n/a" if s["degenerate"] else f3(s["mdd_plan"]),
                     "n/a" if s["degenerate"] else f3(s["mdd_t"]),
                     "n/a" if s["degenerate"] else f3(s["mdd_t_holm1"]), verdict])
        out.append(dict(item="test", name=name, **{k: v for k, v in s.items()}))
    L += table(["Comparison", "n", "Difference", "95% bootstrap", "95% t", "p (t)", "p Holm", "p boot",
                "p perm (#perms)", "p perm Holm", "MDD plan (unadj.)", "MDD t (unadj.)",
                f"MDD t (Holm 1st step, alpha/{m_fam or 9})", "Verdict"], rows)
    L.append("\nDecision: 'difference detected' iff Holm-adjusted p < 0.05 and |difference| >= 0.05; p is the t-test p, "
             "or the exact permutation p when the seed-level values have zero variance (t undefined; 'degenerate'). "
             "'Fragile' = detected by the t-test, but the permutation p, Holm-adjusted in the same family, is >= 0.05; "
             "for (a) with 4 seeds every detection is fragile (smallest sign-flip p 0.125), and for (b) a perfectly "
             "separated 4-vs-4 split gives p 0.029 before adjustment. "
             "MDD (80% power): plan = 2.97 SD sqrt(2/n) (one-sample sqrt(1/n)), unadjusted; t = (t_{1-alpha/2} + t_0.80) SE. "
             "Holm tests the smallest p at alpha/m and the largest at alpha, so the MDD a given test actually needs lies "
             "between 'MDD t (unadj.)' (a lower bound) and 'MDD t (Holm 1st step)'. An MDD above 1 means no difference "
             "in capture rate could have been detected at that level.\n")

    # Groups per arm
    L.append("## Map groups (vs P5, validated eps; mean over seeds [95% CI over seeds])\n")
    rows = []
    for g in ("in_family", "handcrafted", "borderless"):
        r = [g, len(GROUPS[g])]
        for arm in ARMS:
            v = [x for x in (headline(p, GROUPS[g])[0] for p in e3[arm]) if x is not None]
            if v:
                lo, hi, _ = bca(v, rng, a.boot)
                r.append(f"{mean(v):.3f} [{f3(lo)}, {f3(hi)}]")
                out.append(dict(item="group", group=g, arm=arm, mean=mean(v), lo=lo, hi=hi, n=len(v)))
            else:
                r.append("-")
        r.append(f3(data.pmean(g4, GROUPS[g])[0]) if g4 else "-")
        uv = [x for x in (headline(u, GROUPS[g])[0] for u in unt) if x is not None]
        r.append(f3(mean(uv)) if uv else "-")
        for arm in ARMS:
            ev = [x for x in (headline(p, E1_GROUPS[g])[0] for p in e1[arm]) if x is not None]
            r.append(f3(mean(ev)) if ev else "-")
        rows.append(r)
    r = [f"{INFEASIBLE} (infeasible, descriptive)", 1]
    for arm in ARMS:
        v = [x for x in (data.rate(p, INFEASIBLE) for p in e3[arm]) if x is not None]
        r.append(f3(mean(v)) if v else "-")
    r.append(f3(data.rate(g4, INFEASIBLE)) if g4 else "-")
    uv = [x for x in (data.rate(u, INFEASIBLE) for u in unt) if x is not None]
    r.append(f3(mean(uv)) if uv else "-")
    for arm in ARMS:
        ev = [x for x in (data.rate(p, INFEASIBLE) for p in e1[arm]) if x is not None]
        r.append(f3(mean(ev)) if ev else "-")
    rows.append(r)
    L += table(["Group", "Maps"] + [ARM_NAME[x] for x in ARMS] + ["G4", "Untrained (mean)"]
               + [f"E1 {ARM_NAME[x]} ({E1_TAG})" for x in ARMS], rows)
    L.append(f"\nE1 columns exclude E1's training map: handcrafted over {len(E1_GROUPS['handcrafted'])} maps (no loops_a), "
             f"borderless over {len(E1_GROUPS['borderless'])} maps (no loops_a_wrap); all other columns use every map "
             "of the group.\n")

    # Per map
    def per_map_table(opp, mode):
        rows = []
        for m in ALL_MAPS:
            r = [m + (" (infeasible)" if m == INFEASIBLE else " (E1 training map)" if m in E1_EXCLUDED else "")]
            for arm in ARMS:
                v = [x for x in (data.rate(p, m, opp, mode) for p in e3[arm]) if x is not None]
                r.append(f"{mean(v):.3f} ({len(v)})" if v else "-")
            g = data.rate(g4, m, opp, mode) if g4 else None
            r.append(f3(g))
            uv = [x for x in (data.rate(u, m, opp, mode) for u in unt) if x is not None]
            r.append(f3(mean(uv)) if uv else "-")
            for arm in ARMS:
                ev = [x for x in (data.rate(p, m, opp, mode) for p in e1[arm]) if x is not None]
                r.append(f3(mean(ev)) if ev else "-")
            rows.append(r)
        return table(["Map"] + [f"{ARM_NAME[x]} (seeds)" for x in ARMS] + ["G4", "Untrained"]
                     + [f"E1 {ARM_NAME[x]}" for x in ARMS], rows)

    L.append("## Per map vs P5 (validated eps; mean over seeds)\n")
    L += per_map_table("P5", "val")
    L.append("")

    # Bordered vs borderless
    L.append("## Bordered vs borderless (descriptive; per seed, then mean [95% CI])\n")
    L.append(f"All: mean over {len(BORDERED)} bordered feasible maps minus mean over {len(BORDERLESS)} borderless feasible maps. "
             f"Matched: mean over the {len(PAIRS)} handcrafted pairs of (map - map_wrap), vendored excluded.\n")
    rows = []
    for arm in ARMS:
        for label, fn in (("all", lambda p: _diff(headline(p, BORDERED), headline(p, BORDERLESS), strict)),
                          ("matched", lambda p: _pairs(data, p, PAIRS))):
            v = [x for x in (fn(p) for p in e3[arm]) if x is not None]
            if v:
                lo, hi, _ = bca(v, rng, a.boot)
                rows.append([ARM_NAME[arm], label, ", ".join(f"{x:+.3f}" for x in v), f"{mean(v):+.3f} [{fs(lo)}, {fs(hi)}]"])
                out.append(dict(item="border_contrast", arm=arm, kind=label, mean=mean(v), lo=lo, hi=hi, n=len(v)))
    for label, fn in (("all", lambda p: _diff(headline(p, BORDERED), headline(p, BORDERLESS), strict)),
                      ("matched", lambda p: _pairs(data, p, PAIRS))):
        if g4 and fn(g4) is not None:
            rows.append(["G4 eps 0", label, f"{fn(g4):+.3f}", "-"])
    L += table(["Policy", "Contrast", "Per seed", "Mean [95% CI]"], rows)
    L.append("")

    # P3
    L.append("## Opponent generalisation: vs P3 (descriptive; 17 feasible maps, validated eps)\n")
    rows = []
    for arm in ARMS:
        v = [x for x in (headline(p, FEASIBLE, "P3")[0] for p in e3[arm]) if x is not None]
        if v:
            lo, hi, _ = bca(v, rng, a.boot)
            rows.append([ARM_NAME[arm], len(v), ", ".join(f"{x:.3f}" for x in v), f"{mean(v):.3f} [{f3(lo)}, {f3(hi)}]",
                         f3(mean([x for x in (headline(p, FEASIBLE, 'P3', 'eps0')[0] for p in e3[arm]) if x is not None]))])
            out.append(dict(item="p3_headline", arm=arm, mean=mean(v), lo=lo, hi=hi, n=len(v)))
    if g4 and data.pmean(g4, FEASIBLE, "P3")[0] is not None:
        rows.append(["G4 eps 0", 1, cell(*data.pmean(g4, FEASIBLE, "P3")), "-", "-"])
    for u in unt:
        if data.pmean(u, FEASIBLE, "P3")[0] is not None:
            rows.append([u, 1, cell(*data.pmean(u, FEASIBLE, "P3")), "-", cell(*data.pmean(u, FEASIBLE, "P3", "eps0"))])
    for arm in ARMS:
        v = [x for x in (headline(p, E1CMP, "P3")[0] for p in e1[arm]) if x is not None]
        v0 = [x for x in (headline(p, E1CMP, "P3", "eps0")[0] for p in e1[arm]) if x is not None]
        if v:
            rows.append([f"E1 {ARM_NAME[arm]} (15 maps, {E1_TAG})", len(v), "-", f3(mean(v)), f3(mean(v0) if v0 else None)])
    L += table(["Policy", "Seeds", "Per seed", "Mean [95% CI]", "Mean at eps 0"], rows)
    L.append("\nPer map vs P3:\n")
    L += per_map_table("P3", "val")
    L.append("")

    # eps 0 sensitivity
    L.append("## Sensitivity: everything at eps 0 (not Holm-corrected)\n")
    rows = []
    x0 = {arm: [v for v in (headline(p, mode="eps0")[0] for p in e3[arm]) if v is not None] for arm in ARMS}
    g40 = headline(g4, mode="eps0")[0] if g4 else None
    sens = []
    if g40 is not None:
        sens += [(f"(a) {ARM_NAME[arm]} vs G4", compare(x0[arm], None, g40, rng, a.boot)) for arm in ARMS if x0[arm]]
    sens += [(f"(b) {ARM_NAME[x]} vs {ARM_NAME[y]}", compare(x0[x], x0[y], None, rng, a.boot))
             for x, y in (("vdn", "shared"), ("vdn", "independent"), ("shared", "independent")) if x0[x] and x0[y]]
    for arm in ARMS:
        e3v = [v for v in (headline(p, E1CMP, mode="eps0")[0] for p in e3[arm]) if v is not None]
        e1v = [v for v in (headline(p, E1CMP, mode="eps0")[0] for p in e1[arm]) if v is not None]
        if e3v and e1v:
            sens.append((f"(c) {ARM_NAME[arm]}: E3 vs E1 (15 maps)", compare(e3v, e1v, None, rng, a.boot)))
    for name, s in sens:
        if s.get("degenerate"):
            rows.append([name, fs(s.get("diff")), "n/a", f"n/a (zero variance; permutation p {fp(s.get('p_perm'))})"])
        else:
            rows.append([name, fs(s.get("diff")), f"[{fs(s.get('t_lo'))}, {fs(s.get('t_hi'))}]", fp(s.get("p_t"))])
    L += table(["Comparison at eps 0", "Difference", "95% t", "p (t, unadjusted)"], rows)
    L.append("\nArm headline at eps 0: " + "; ".join(f"{ARM_NAME[arm]} {f3(mean(x0[arm]) if x0[arm] else None)}" for arm in ARMS)
             + (f"; G4 {f3(g40)}" if g40 is not None else "") + ".\n")

    # E1 training map
    L.append("## loops_a and loops_a_wrap (E1's training map; excluded from the E3-vs-E1 test)\n")
    rows = []
    for arm in ARMS:
        r = [ARM_NAME[arm]]
        for m in E1_EXCLUDED:
            v3 = [x for x in (data.rate(p, m) for p in e3[arm]) if x is not None]
            v1 = [x for x in (data.rate(p, m) for p in e1[arm]) if x is not None]
            r += [f3(mean(v3)) if v3 else "-", f3(mean(v1)) if v1 else "-"]
        r += [f3(mean(e3_15[arm])) if e3_15[arm] else "-", f3(mean(e1_15[arm])) if e1_15[arm] else "-"]
        rows.append(r)
    L += table(["Arm", "loops_a E3", "loops_a E1", "loops_a_wrap E3", "loops_a_wrap E1", "15-map mean E3",
                "15-map mean E1"], rows)
    if thr15 is not None:
        def n_above(pols):
            v = [x for x in (headline(p, E1CMP)[0] for p in pols) if x is not None]
            return f"{sum(x > thr15 for x in v)}/{len(v)}"
        L.append(f"\nSeeds 'learned' on the 15 maps without loops_a / loops_a_wrap (15-map mean > max untrained 15-map "
                 f"mean + {LEARNED_MARGIN} = {f3(thr15)}; PROTOCOL 5, context): E3 "
                 + "; ".join(f"{ARM_NAME[arm]} {n_above(e3[arm])}" for arm in ARMS) + " | E1 "
                 + "; ".join(f"{ARM_NAME[arm]} {n_above(e1[arm])}" for arm in ARMS if e1[arm]) + ".")
    L.append("")

    # Cooperation
    L.append("## Cooperation measures (test maps vs P5, validated eps, pooled episodes; descriptive)\n")
    rows = []
    lim = data.manifest.get("limit", "0")
    ep_dir = os.path.join(D, "episodes" if lim in ("", "0") else f"episodes_limit{lim}")
    groups = [(ARM_NAME[arm], e3[arm], FEASIBLE, "17 feasible") for arm in ARMS] + \
             [("untrained (all)", unt, FEASIBLE, "17 feasible")] + \
             [(f"E1 {ARM_NAME[arm]}", e1[arm], E1CMP, f"15 ({E1_TAG})") for arm in ARMS]
    bad_ep = []
    for name, pols, maps, mlabel in groups:
        c = _coop(ep_dir, pols, maps, bad_ep)
        if c:
            cap, inter, sand, bun, n = c
            rows.append([name, mlabel, n, cap, f3(inter / cap) if cap else "-", f3(sand / cap) if cap else "-",
                         f"{bun:.3f}"])
    L += table(["Policies", "Maps", "Episodes", "Captures", "Interception share", "Sandwich share", "Bunching"], rows)
    if bad_ep:
        L.append("\n**Malformed per-episode rows skipped** (rerun eval_e3.py, which re-runs such units): "
                 + "; ".join(bad_ep))
    L.append("\nG4 vs P5 is reused from `results/e3_baselines/` and has no per-episode file.\n")

    if incomplete:
        L.append("## Incomplete per-policy means (excluded from every aggregate and test)\n")
        L += ["- " + x for x in sorted(incomplete)]
        L.append("")
    L.append("## Notes\n")
    L.append("- Intervals over seeds with n = 4 are wide and bootstrap intervals under-cover at this n; the t interval is printed for that reason.")
    L.append("- The G4 number is treated as fixed in (a); its binomial SE is printed in the reference table.")
    L.append("- E1 models are evaluated at their E1-validated eps (selected on loops_a); E3 policies at eps validated on the E3 validation maps. The eps-0 section is the symmetric check.")
    L.append("- Every E1 aggregate (15-map mean, group means, P3, learned-seed count, cooperation) excludes E1's training map "
             "loops_a and its copy loops_a_wrap; those two maps are reported per map only.")
    L.append("- Deviations from PROTOCOL.md: none recorded by this script. List any here by hand.")
    write(D, L, out)


def _diff(a, b, strict=True):
    if a[0] is None or b[0] is None or (strict and (a[1] < a[2] or b[1] < b[2])):
        return None
    return a[0] - b[0]


def _pairs(data, pol, pairs):
    v = []
    for m, w in pairs:
        x, y = data.rate(pol, m), data.rate(pol, w)
        if x is None or y is None:
            return None
        v.append(x - y)
    return mean(v)


def _coop(ep_dir, pols, maps, bad):
    cap = inter = sand = n = 0
    bun = 0.0
    for p in pols:
        for m in maps:
            path = os.path.join(ep_dir, f"{p}__{m}.csv")
            if not os.path.exists(path):
                continue
            nbad = 0
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        b = float(r["bunching"])
                        c = r["captured"] == "1"
                        i, s = (int(r["interception"]), int(r["sandwich"])) if c else (0, 0)
                    except (KeyError, TypeError, ValueError):
                        nbad += 1
                        continue
                    n += 1
                    bun += b
                    if c:
                        cap += 1
                        inter += i
                        sand += s
            if nbad:
                bad.append(f"{os.path.basename(path)}: {nbad}")
    return (cap, inter, sand, bun / n, n) if n else None


def write(D, L, out):
    with open(os.path.join(D, "REPORT_STATS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    keys = sorted({k for r in out for k in r})
    with open(os.path.join(D, "analysis.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["item"])
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\n".join(L))


if __name__ == "__main__":
    main()
