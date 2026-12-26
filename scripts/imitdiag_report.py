#!/usr/bin/env python3
"""Tables of the imitation diagnostics (results/imitdiag/PROTOCOL.md).

  imitdiag_report.py best   --out DIR   writes DIR/BEST_ARCH by the pre-registered rule
  imitdiag_report.py tables --out DIR   writes DIR/TABLES.md from the CSVs under DIR

Reads only files written by scripts/run_imitdiag.sh. No test map is involved.
"""
import argparse
import csv
import glob
import os
import sys

HEADS = ["shared", "joint"]
ARMS = ["reg24", "base40", "base200", "wide", "s1", "s1w2"]
ARM_NOTE = {
    "reg24": "registered 24-map run, seed 0 (existing net, 40 epochs on 24 maps)",
    "base40": "existing net, 40 epochs",
    "base200": "existing net, 200 epochs",
    "wide": "channels x4, FC 256, 60 epochs",
    "s1": "first conv stride 1, 60 epochs",
    "s1w2": "first conv stride 1, channels x2, FC 256, 30 epochs",
}


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def state_rates(path):
    """Pooled valid rate per (subset, kind) and the 'both kinds' mean per subset."""
    acc = {}
    for r in rows(path):
        k = (r["subset"], r["kind"])
        n, v = acc.get(k, (0, 0))
        acc[k] = (n + int(r["n"]), v + int(r["valid"]))
    out = {}
    for (subset, kind), (n, v) in acc.items():
        out[(subset, kind)] = v / n if n else float("nan")
    for subset in {s for s, _ in acc}:
        if (subset, "trajectory") in out and (subset, "uniform") in out:
            out[(subset, "both")] = 0.5 * (out[(subset, "trajectory")] + out[(subset, "uniform")])
    return out


def episode_stats(path):
    rs = rows(path)
    if not rs:
        return None
    catch = sum(float(r["capture_rate"]) for r in rs) / len(rs)
    forced = sum(int(r["onpolicy_forced"]) for r in rs)
    valid = sum(int(r["onpolicy_valid"]) for r in rs)
    return {"catch": catch, "onpolicy": valid / forced if forced else float("nan"),
            "episodes": sum(int(r["episodes"]) for r in rs),
            "per_map": {r["map"]: float(r["capture_rate"]) for r in rs}}


def kv(path):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.startswith("#"):
                k, v = line.rstrip("\n").split("=", 1)
                out[k] = v
    return out


def f3(x):
    return "-" if x is None or x != x else f"{x:.3f}"


def pct(a, b):
    return "-" if not b else f"{100.0 * a / b:.3f}%"


def trained_both(out, name):
    return state_rates(f"{out}/d2/{name}/last.states.csv").get(("trained", "both"))


def cmd_best(out):
    score = {}
    for arm in ["base200", "wide", "s1"]:
        vals = [trained_both(out, f"m4_{arm}_{h}") for h in HEADS]
        if any(v is None for v in vals):
            sys.exit(f"imitdiag_report best: missing state metrics of m4_{arm}")
        score[arm] = sum(vals) / len(vals)
    best = "s1" if score["s1"] >= score["wide"] else "wide"
    if score[best] <= score["base200"]:
        best = "base"
    with open(f"{out}/BEST_ARCH", "w") as f:
        f.write(best + "\n")
    with open(f"{out}/BEST_ARCH.txt", "w") as f:
        f.write("# trained-state valid rate (both kinds), mean of the two heads, 4-map subset\n")
        for arm, v in score.items():
            f.write(f"{arm} {v:.6f}\n")
        f.write(f"best {best}\n")
    print(f"best architecture: {best} ({score})")


def d1_tables(out, w):
    maps = rows(f"{out}/d1/obs_maps.csv")
    col = rows(f"{out}/d1/obs_collisions.csv")
    if not maps:
        return
    w("## D1. Observation sufficiency and label consistency\n")
    w("### D1a. Inputs that collide (all ordered non-terminal states with finite T, 24 training maps)\n")
    w("Enumerated with the input keys (`ObsKeyTable`); `bound` = 1 - unavoidable / states.\n")
    w("| obs | decision maker | states | distinct inputs | groups of >= 2 states | states in them | groups with no common optimal action | unavoidable errors | bound on valid rate |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in col:
        if r["scope"] != "ALL-enumerated":
            continue
        items = int(r["items"])
        w(f"| {r['obs']} | {r['target']} | {items} | {r['groups']} | {r['collision_groups']} | "
          f"{r['collision_items']} | {r['conflict_groups']} | {r['unavoidable']} | "
          f"{1.0 - int(r['unavoidable']) / items:.6f} |")
    w("")
    w("The same count on the distinct labelled states of all 24 maps pooled, with hashes of the exact encoder output:\n")
    w("| obs | decision maker | states | distinct inputs | groups of >= 2 states | groups with no common optimal action | unavoidable errors |")
    w("|---|---|---|---|---|---|---|")
    for r in col:
        if r["scope"] != "ALL-labelled-exact-hash":
            continue
        w(f"| {r['obs']} | {r['target']} | {r['items']} | {r['groups']} | {r['collision_groups']} | "
          f"{r['conflict_groups']} | {r['unavoidable']} |")
    w("")
    chk = f"{out}/d1/obs_check.txt"
    if os.path.exists(chk):
        tail = [l.strip() for l in open(chk) if l.startswith("wall planes") or l.startswith("failed")]
        w("Checks (`d1/obs_check.txt`): " + "; ".join(tail) + ".\n")
    per_map_collisions = [r for r in col if not r["scope"].startswith("ALL") and int(r["collision_groups"]) > 0]
    w(f"Maps with any colliding input (any obs, any decision maker): {len({r['scope'] for r in per_map_collisions})}.\n")

    w("### D1b / D1c. Structure of the label sets (independent of the observation)\n")
    w("| states | n | A* not a product set | marginal argmax invalid (ties: lowest index) | marginal argmax invalid (some tie-break) | both ghosts on one cell | ... and no optimal action (a, a) | mean size of A* | mean legal joint actions |")
    w("|---|---|---|---|---|---|---|---|---|")
    for pre, label in [("all", "all states, 24 maps"), ("traj", "labelled, on-trajectory"), ("unif", "labelled, uniform")]:
        t = {c: sum(int(m[f"{pre}_{c}"]) for m in maps) for c in
             ["n", "nonproduct", "marg_invalid_low", "marg_invalid_any", "same_cell", "same_cell_nodiag", "sum_optimal", "sum_legal"]}
        n = t["n"]
        w(f"| {label} | {n} | {pct(t['nonproduct'], n)} | {pct(t['marg_invalid_low'], n)} | "
          f"{pct(t['marg_invalid_any'], n)} | {pct(t['same_cell'], n)} | {pct(t['same_cell_nodiag'], n)} | "
          f"{t['sum_optimal'] / n:.3f} | {t['sum_legal'] / n:.3f} |")
    w("")
    w("Per map (all states):\n")
    w("| map | n | states | not a product set | marginal argmax invalid (lowest) | same cell | same cell, no (a, a) | on-trajectory: not a product set | on-trajectory: marginal argmax invalid |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m in maps:
        n = int(m["all_n"])
        w(f"| {m['map']} | {m['n']} | {n} | {pct(int(m['all_nonproduct']), n)} | "
          f"{pct(int(m['all_marg_invalid_low']), n)} | {pct(int(m['all_same_cell']), n)} | "
          f"{pct(int(m['all_same_cell_nodiag']), n)} | {pct(int(m['traj_nonproduct']), int(m['traj_n']))} | "
          f"{pct(int(m['traj_marg_invalid_low']), int(m['traj_n']))} |")
    w("")


def d2_tables(out, w):
    names = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{out}/d2/*/"))
    if not names:
        return
    w("## D2. Capacity and optimisation\n")
    for maps, title in [("m4", "4-map subset"), ("m1", "single map (maze_b_s1002)")]:
        w(f"### {title}\n")
        w("| arm | head | parameters | epochs | gradient steps | final train loss | trained valid, on-trajectory | trained valid, uniform | trained valid, both | held-out novel valid, both | on-policy valid | catch vs P5 | epoch where the monitor first reached 0.99 |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            for head in HEADS:
                name = f"{maps}_{arm}_{head}"
                if name not in names:
                    continue
                d = f"{out}/d2/{name}"
                sr = state_rates(f"{d}/last.states.csv")
                ep = episode_stats(f"{d}/last.episodes.csv")
                log = rows(f"{d}/train_log.csv")
                meta = kv(f"{d}/train.txt")
                epochs = steps = loss = first = "-"
                if log:
                    epochs = int(log[-1]["epoch"])
                    ts = int(meta.get("train_states", 0))
                    steps = epochs * ((ts + 255) // 256)
                    loss = f"{float(log[-1]['train_loss']):.4f}"
                    hit = [int(r["epoch"]) for r in log if float(r["train_valid"]) >= 0.99]
                    first = hit[0] if hit else "never"
                w(f"| {arm} | {head} | {meta.get('parameters', '-')} | {epochs} | {steps} | {loss} | "
                  f"{f3(sr.get(('trained', 'trajectory')))} | {f3(sr.get(('trained', 'uniform')))} | "
                  f"{f3(sr.get(('trained', 'both')))} | {f3(sr.get(('heldout', 'both')))} | "
                  f"{f3(ep['onpolicy'] if ep else None)} | {f3(ep['catch'] if ep else None)} | {first} |")
        w("")
    w("Arms: " + "; ".join(f"**{a}** = {ARM_NOTE[a]}" for a in ARMS) + ".\n")
    w("### Catch rate vs P5 per map (4-map subset)\n")
    header = None
    for arm in ARMS:
        for head in HEADS:
            ep = episode_stats(f"{out}/d2/m4_{arm}_{head}/last.episodes.csv")
            if not ep:
                continue
            if header is None:
                header = list(ep["per_map"].keys())
                w("| arm | head | " + " | ".join(header) + " |")
                w("|---|---|" + "---|" * len(header))
            w(f"| {arm} | {head} | " + " | ".join(f3(ep["per_map"].get(m)) for m in header) + " |")
    w("")
    w("### Monitor curves (trained-state subsample of 500 per map and kind; held-out novel)\n")
    w("| run | " + " | ".join(f"e{e}" for e in [5, 10, 20, 40, 60, 100, 150, 200]) + " |")
    w("|---|" + "---|" * 8)
    for name in names:
        log = {int(r["epoch"]): r for r in rows(f"{out}/d2/{name}/train_log.csv")}
        if not log:
            continue
        cells = []
        for e in [5, 10, 20, 40, 60, 100, 150, 200]:
            r = log.get(e)
            cells.append("-" if not r or float(r["train_valid"]) < 0 else
                         f"{float(r['train_valid']):.3f} / {float(r['heldout_valid']):.3f}")
        w(f"| {name} | " + " | ".join(cells) + " |")
    w("")
    if os.path.exists(f"{out}/BEST_ARCH.txt"):
        w("Best-architecture rule (`BEST_ARCH.txt`): " +
          "; ".join(l.strip() for l in open(f"{out}/BEST_ARCH.txt") if not l.startswith("#")) + ".\n")


def d3_tables(out, w):
    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{out}/d3/*/"))
    if not runs:
        return
    w("## D3. DAgger\n")
    w("How to read the round tables. `trained valid` and `held-out novel valid` are pooled over all "
      "states of the set (the values `pm_imit dagger` logs). They are not the mean of the on-trajectory "
      "and the uniform rate that D2 and the last table of this section use, so the same model can show "
      "two slightly different values (for example 0.892 and 0.890). From round 1 on, `held-out novel "
      "valid` is not strictly novel: the DAgger collection leaves out only the benchmark starts, so a "
      "few percent of the held-out states are also visited, labelled and trained on. The counts are in "
      "`REPORT.md`, section D3.\n")
    for name in runs:
        log = rows(f"{out}/d3/{name}/dagger_log.csv")
        if not log:
            continue
        meta = kv(f"{out}/d3/{name}/dagger.txt")
        w(f"### {name} ({meta.get('parameters', '?')} parameters, {float(meta.get('wall_seconds', 0)) / 60:.1f} min)\n")
        w("| round | epochs | DAgger states added | DAgger states total | train loss | trained valid | held-out novel valid | valid on the DAgger states | collection: catch (fresh starts, previous model) | collection: on-policy valid | benchmark catch vs P5 | benchmark on-policy valid |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in log:
            c = int(r["collect_episodes"]) > 0
            w(f"| {r['round']} | {r['epochs']} | {r['new_states']} | {r['agg_states']} | "
              f"{float(r['train_loss']):.4f} | {float(r['trained_valid']):.3f} | {float(r['heldout_valid']):.3f} | "
              f"{f3(float(r['dagger_valid'])) if int(r['agg_states']) else '-'} | "
              f"{f3(float(r['collect_capture_rate'])) if c else '-'} | "
              f"{f3(float(r['collect_valid_rate'])) if c else '-'} | "
              f"{float(r['bench_capture_rate']):.3f} | {float(r['bench_valid_rate']):.3f} |")
        w("")
        bench = rows(f"{out}/d3/{name}/dagger_bench.csv")
        if bench and len({b["map"] for b in bench}) <= 6:
            ms = list(dict.fromkeys(b["map"] for b in bench))
            w("Benchmark catch rate per map and round:\n")
            w("| round | " + " | ".join(ms) + " |")
            w("|---|" + "---|" * len(ms))
            for rd in dict.fromkeys(b["round"] for b in bench):
                cells = {b["map"]: b["capture_rate"] for b in bench if b["round"] == rd}
                w(f"| {rd} | " + " | ".join(f3(float(cells[m])) for m in ms) + " |")
            w("")
    full = f"{out}/d3/full24_shared"
    found = sorted(glob.glob(f"{full}/round*.val.states.csv"))
    if found:
        w("### full24_shared on held-out states and on the validation maps\n")
        w("| model | train maps: trained valid (both) | train maps: held-out novel valid (both) | validation maps: valid, on-trajectory | validation maps: valid, uniform | validation maps: catch vs P5 | validation maps: on-policy valid |")
        w("|---|---|---|---|---|---|---|")
        for p in found:
            r = os.path.basename(p).split(".")[0]
            tr = state_rates(f"{full}/{r}.train.states.csv")
            va = state_rates(p)
            ep = episode_stats(f"{full}/{r}.val.episodes.csv")
            w(f"| {r} | {f3(tr.get(('trained', 'both')))} | {f3(tr.get(('heldout', 'both')))} | "
              f"{f3(va.get(('heldout', 'trajectory')))} | {f3(va.get(('heldout', 'uniform')))} | "
              f"{f3(ep['catch'] if ep else None)} | {f3(ep['onpolicy'] if ep else None)} |")
        w("")
        for p in found:
            r = os.path.basename(p).split(".")[0]
            ep = episode_stats(f"{full}/{r}.val.episodes.csv")
            if ep:
                w(f"Validation catch per map, {r}: " + ", ".join(f"{m} {v:.3f}" for m, v in ep["per_map"].items()) + ".\n")


def cmd_tables(out):
    lines = ["# Imitation diagnostics: measured tables", "",
             "Generated by `scripts/imitdiag_report.py tables`. Protocol: `PROTOCOL.md`; reading: `REPORT.md`.", ""]
    w = lines.append
    d1_tables(out, w)
    d2_tables(out, w)
    d3_tables(out, w)
    with open(f"{out}/TABLES.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}/TABLES.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["best", "tables"])
    ap.add_argument("--out", default="results/imitdiag")
    a = ap.parse_args()
    (cmd_best if a.cmd == "best" else cmd_tables)(a.out)


if __name__ == "__main__":
    main()
