#!/usr/bin/env python3
"""Task 1: discounted returns for capture vs timeout, step-cost analysis, PBRS magnitudes.

Convention: joint steps k = 1..T. The reward of step k is discounted by gamma^(k-1)
(the first reward is undiscounted). "Capture at t" = capture happens on step t (episode
length t). "Timeout at H" = H steps, none of which is a capture; terminal, no bootstrap.

Reward variants
  V1a: +1 on the capture step, -c on every NON-capture step (capture-step reward = +1)
  V1b: -c on EVERY step including the capture step (capture-step reward = 1 - c)
  V2 : +1 on capture, 0 otherwise
"""
import math, sys

GAMMAS = [0.98, 0.99, 0.995, 0.997, 1.0]
HS = [100, 200, 300, 500]
TS = [10, 20, 30, 50, 100, 200, 300, 499]
C = 0.001
C_SENS = [0.0, 0.0001, 0.001, 0.003, 0.01]


def S(g, n):
    """sum_{k=0}^{n-1} g^k"""
    if n <= 0:
        return 0.0
    return float(n) if g == 1.0 else (1 - g ** n) / (1 - g)


def G_cap(v, g, t, c=C):
    if v == "V1a":
        return -c * S(g, t - 1) + g ** (t - 1)
    if v == "V1b":
        return -c * S(g, t) + g ** (t - 1)
    if v == "V2":
        return g ** (t - 1)
    raise ValueError(v)


def G_to(v, g, H, c=C):
    if v in ("V1a", "V1b"):
        return -c * S(g, H)
    return 0.0


def eff_h(g):
    return math.inf if g == 1.0 else 1 / (1 - g)


def t_indist(v, g, H, c=C, thr=0.05):
    """smallest t<=H with gap(t) < thr, or None"""
    for t in range(1, H + 1):
        if G_cap(v, g, t, c) - G_to(v, g, H, c) < thr:
            return t
    return None


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if math.isinf(x):
        return "inf"
    return f"{x:.{nd}f}"


out = []
P = out.append

P("## T1.1 Effective horizon\n")
P("| gamma | 1/(1-gamma) | steps until gamma^k < 0.05 | gamma^99 | gamma^199 | gamma^299 | gamma^499 |")
P("|---|---|---|---|---|---|---|")
for g in GAMMAS:
    k05 = "never" if g == 1.0 else str(math.ceil(math.log(0.05) / math.log(g)))
    P(f"| {g} | {fmt(eff_h(g),1)} | {k05} | {g**99:.4f} | {g**199:.4f} | {g**299:.4f} | {g**499:.4f} |")
P("")

for v in ["V1a", "V1b", "V2"]:
    P(f"## T1.2 Returns, variant {v} (c={C if v!='V2' else 0})\n")
    P("Each cell: G(capture at t) / gap = G(capture at t) - G(timeout at H). '.' = t > H.\n")
    for H in HS:
        P(f"**H = {H}**\n")
        hdr = "| gamma | G(timeout H) | " + " | ".join(f"t={t}" for t in TS if t <= H) + " | V(200)/V(20) | Q range [min,max] |"
        P(hdr)
        P("|" + "---|" * (hdr.count("|") - 1))
        for g in GAMMAS:
            to = G_to(v, g, H)
            cells = []
            for t in TS:
                if t > H:
                    continue
                gc = G_cap(v, g, t)
                cells.append(f"{gc:.4f} / {gc-to:.4f}")
            ratio = G_cap(v, g, 200) / G_cap(v, g, 20) if H >= 200 else None
            qmax = G_cap(v, g, 1)
            qmin = to  # worst case: timeout from the start with H steps to go
            P(f"| {g} | {to:.4f} | " + " | ".join(cells) + f" | {fmt(ratio)} | [{qmin:.4f}, {qmax:.4f}] |")
        P("")

P("## T1.3 Ratio capture-at-200 / capture-at-20 (independent of H for H>=200)\n")
P("| gamma | V1a | V1b | V2 |")
P("|---|---|---|---|")
for g in GAMMAS:
    P(f"| {g} | " + " | ".join(f"{G_cap(v,g,200)/G_cap(v,g,20):.4f}" for v in ["V1a", "V1b", "V2"]) + " |")
P("")

P("## T1.4 (i) Latest distinguishable capture: smallest t with gap(t) < 0.05 (\"-\" = never within H)\n")
P("| gamma | H | V1a (c=0.001) | V1b (c=0.001) | V2 | V1a gap at t=H-1 | V2 gap at t=H-1 |")
P("|---|---|---|---|---|---|---|")
for g in GAMMAS:
    for H in HS:
        P(f"| {g} | {H} | {fmt(t_indist('V1a',g,H))} | {fmt(t_indist('V1b',g,H))} | {fmt(t_indist('V2',g,H))} | "
          f"{G_cap('V1a',g,H-1)-G_to('V1a',g,H):.4f} | {G_cap('V2',g,H-1):.4f} |")
P("")

P("### Sensitivity of (i) to c (V1a): smallest t with gap < 0.05\n")
P("| gamma | H | " + " | ".join(f"c={c}" for c in C_SENS) + " |")
P("|---|---|" + "---|" * len(C_SENS))
for g in GAMMAS:
    for H in HS:
        P(f"| {g} | {H} | " + " | ".join(fmt(t_indist('V1a', g, H, c)) for c in C_SENS) + " |")
P("")

P("## T1.5 (ii) Step cost: redundant or dominant?\n")
P("Per-step urgency (value of capturing one step earlier) under V1a/V1b: G(t)-G(t+1) = gamma^(t-1) * (c + 1 - gamma);"
  " the step cost's share of it is c/(c+1-gamma), independent of t. Under V2 it is gamma^(t-1)*(1-gamma).\n")
P("| gamma | c | urgency at t=1 (V1) | urgency at t=1 (V2) | step-cost share | total discounted cost over H=500 c*S(500) | min t with G_V1a(t)<0 (capture worth less than 0) | verdict |")
P("|---|---|---|---|---|---|---|---|")
for g in GAMMAS:
    for c in C_SENS[1:]:
        share = c / (c + 1 - g)
        neg = None
        for t in range(1, 2001):
            if G_cap("V1a", g, t, c) < 0:
                neg = t
                break
        if share < 0.10:
            verd = "redundant (<10% of urgency)"
        elif share > 0.5:
            verd = "dominant (>50%)" + (" / sole" if g == 1.0 else "")
        else:
            verd = "both matter"
        P(f"| {g} | {c} | {c+1-g:.5f} | {1-g:.5f} | {share:.3f} | {c*S(g,500):.4f} | {fmt(neg)} | {verd} |")
P("")

# ---------------- shaping ----------------
P("## T1.6 Potential-based shaping F = lambda*(gamma*Phi' - Phi), Phi = -d/43 in [-1,0]\n")
D = 1 / 43
P("Grid over Phi in {-k/43 : k=0..43}. Cases: approach (Phi' = Phi + 1/43), retreat (Phi' = Phi - 1/43), no change (Phi' = Phi).\n")
P("| lambda | gamma | max |F| approach (at Phi) | max |F| retreat (at Phi) | max |F| no change (at Phi) | F(no change, Phi=-1) sign | F capture from adjacent (Phi=-1/43 -> 0) |")
P("|---|---|---|---|---|---|---|")
for lam in [0.1, 0.5, 1.0]:
    for g in GAMMAS:
        best = {}
        for name, dlt in [("app", D), ("ret", -D), ("none", 0.0)]:
            m, arg = -1, None
            for k in range(0, 44):
                phi = -k / 43
                phi2 = phi + dlt
                if phi2 > 1e-12 or phi2 < -1 - 1e-12:
                    continue
                f = lam * (g * phi2 - phi)
                if abs(f) > m:
                    m, arg = abs(f), (phi, f)
            best[name] = (m, arg)
        f_none_far = lam * (g * -1 - -1)
        f_cap = lam * (0 - (-D))
        P(f"| {lam} | {g} | {best['app'][0]:.5f} (Phi={best['app'][1][0]:.3f}) | {best['ret'][0]:.5f} (Phi={best['ret'][1][0]:.3f}) | "
          f"{best['none'][0]:.5f} (Phi={best['none'][1][0]:.3f}) | {'+' if f_none_far>0 else ('0' if f_none_far==0 else '-')}{abs(f_none_far):.5f} | {f_cap:.5f} |")
P("")

P("### Episode totals for a TIMEOUT at H (shaping only, start Phi_0, constant distance through the episode)\n")
P("Telescoping: discounted total sum_{k=0}^{H-1} gamma^k F_k = lambda*(gamma^H * Phi(s_H) - Phi_0).\n"
  "Correct convention: Phi(s_H)=0 for the terminal state -> total = -lambda*Phi_0 (policy-independent constant).\n"
  "Violated: Phi(s_H) = the real potential of the last state -> total = lambda*(gamma^H*Phi_H - Phi_0); the policy-dependent part lambda*gamma^H*Phi_H is a bias.\n"
  "Also given: the last-step shaping reward under the correct convention, F_last = lambda*(0 - Phi_{H-1}) (undiscounted, as seen by the learner at that transition), and the UNDISCOUNTED sum.\n")
P("| lambda | gamma | H | Phi (constant) | disc. total, Phi_T=0 | disc. total, violated | bias (violated - correct) | bias / V2 gap at t=H-1 | F_last (Phi_T=0) | last-transition bias lambda*gamma*Phi_H | undisc. sum, Phi_T=0 | undisc. sum, violated |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
for lam in [0.1, 0.5, 1.0]:
    for g in [0.99, 0.995, 1.0]:
        for H in [300, 500]:
            for phi in [-1.0, -0.5, -1 / 43]:
                # trajectory Phi_0..Phi_{H-1} = phi, s_H terminal
                disc_ok = sum(g ** k * lam * (g * (phi if k < H - 1 else 0.0) - phi) for k in range(H))
                disc_bad = sum(g ** k * lam * (g * phi - phi) for k in range(H))
                und_ok = sum(lam * (g * (phi if k < H - 1 else 0.0) - phi) for k in range(H))
                und_bad = sum(lam * (g * phi - phi) for k in range(H))
                bias = disc_bad - disc_ok
                v2gap = g ** (H - 2)
                P(f"| {lam} | {g} | {H} | {phi:.4f} | {disc_ok:.4f} | {disc_bad:.4f} | {bias:.4f} | {abs(bias)/v2gap:.3f} | {lam*(-phi):.4f} | {lam*g*phi:.4f} | {und_ok:.4f} | {und_bad:.4f} |")
P("")

text = "\n".join(out)
open(sys.argv[1] if len(sys.argv) > 1 else "task1_tables.md", "w").write(text)
print(text)
