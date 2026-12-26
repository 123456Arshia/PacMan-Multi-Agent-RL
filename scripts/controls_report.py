"""Rebuild every table of the matched-controls study from its archived episodes.

Needs NumPy only. Add --check to compare with the committed tables. Intervals are
percentile bootstraps over ten seeds and all maps of a split, resampled independently.
The seeds-only interval is the paired Student interval used by the horizon study.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controls"
DRAWS = 20000
T_975_DF9 = 2.2621571628540993
CRITICS = ("hybrid", "qr", "flow")
ARMS = tuple(c + s for c in CRITICS for s in ("", "_n5", "_kl", "_n5_kl")) + (
    "hybrid_fast", "hybrid_n5_fast")
HORIZON = ("base", "clock", "nstep", "imitate", "priority", "calibrate", "mask", "clock_il",
           "horizon_il", "full", "qr", "flow")
EVADERS = ("P5", "P5eta:0.05", "P5eta:0.1", "P5eta:0.25", "P3", "P1")
SHORT, LONG = 48, 192


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    for line in (DATA/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(hashlib.sha256((DATA/name).read_bytes()).hexdigest() == digest, f"Changed {name}")


class Study:
    """Capture counts as [map, seed] arrays keyed by split, evader and controller."""

    def __init__(self):
        with np.load(DATA/"episodes.npz") as f:
            index = json.loads(str(f["index"]))
            models, steps, won = f["models"], f["steps"], f["captured"]
            forecast, g4 = f["forecast"].astype(np.float64), f["g4"]
        self.rate, self.steps, self.first, self.g4 = {}, {}, {}, {}
        self.maps = defaultdict(list)
        cells = defaultdict(dict)
        i = j = k = 0
        for b in index:
            n = b["starts"]
            key = b["suite"], b["split"], b["evader"]
            self.maps[key].append(b["map"])
            for name in models[i:i+b["models"]]:
                block = slice(j, j+n)
                require(((steps[block] == 100) | won[block]).all() and (steps[block] >= 1).all(),
                        "Invalid episode length")
                controller, seed = str(name).rsplit("/", 1)
                cells[key + (controller,)][b["map"], int(seed)] = (won[block], steps[block], forecast[block])
                j += n
            self.g4[key + (b["map"],)] = g4[k:k+n].mean()
            i += b["models"]
            k += n
        require(j == len(steps) and i == len(models), "Trailing episodes")
        for key, grid in cells.items():
            maps = self.maps[key[:3]]
            require(len(grid) == 10*len(maps), f"Incomplete grid {key}")
            table = [[grid[m, s] for s in range(10)] for m in maps]
            self.rate[key] = np.array([[100*c[0].mean() for c in row] for row in table])
            self.steps[key] = table
            if np.isfinite(table[0][0][2]).all():
                self.first[key] = (np.array([[c[2] for c in row] for row in table]),
                                   np.array([[c[0] for c in row] for row in table]))

    def scripted(self, key):
        """G4 plays each start once, so its rate repeats across the seed axis."""
        return np.repeat([[100*self.g4[key + (m,)]] for m in self.maps[key]], 10, axis=1)

    def g4_rate(self, key):
        return 100*np.mean([self.g4[key + (m,)] for m in self.maps[key]])


def archived_rates():
    """Published [map, seed] capture rates, with maps in alphabetical order."""
    with (ROOT/"results/horizon/by_map_seed.csv").open() as f:
        rows = list(csv.DictReader(f))
    maps = sorted({r["map"] for r in rows})
    out = {k: np.full((12, 10), np.nan) for k in HORIZON}
    for r in rows:
        out[r["policy"]][maps.index(r["map"]), int(r["seed"])] = 100*int(r["captures"])/int(r["episodes"])
    require(all(np.isfinite(v).all() for v in out.values()), "Incomplete archived table")
    return out


def resample(m, s, rng):
    """Bootstrap weights for m maps and s seeds, drawn independently."""
    return (rng.multinomial(m, np.full(m, 1/m), DRAWS)/m, rng.multinomial(s, np.full(s, 1/s), DRAWS)/s)


@lru_cache(maxsize=None)
def draws(m, s):
    """Every table of one shape shares these draws, so no result depends on row order."""
    return resample(m, s, np.random.default_rng(20261225))


def interval(d, weights):
    """Two-way percentile interval for the mean of a [map, seed] difference matrix."""
    wm, ws = weights
    return np.percentile(((wm @ d)*ws).sum(1), [2.5, 97.5])


def contrast(a, b):
    d = a - b
    low, high = interval(d, draws(*d.shape))
    seeds = d.mean(0)
    half = T_975_DF9*seeds.std(ddof=1)/math.sqrt(len(seeds))
    return dict(delta_pp=d.mean(), low_pp=low, high_pp=high, seeds_low_pp=seeds.mean()-half,
                seeds_high_pp=seeds.mean()+half, seeds_ahead=int((seeds > 0).sum()),
                maps_ahead=int((d.mean(1) > 0).sum()), maps=len(d),
                resolved=int(low > 0 or high < 0))


def ece(prob, hit, bins=10):
    which = np.minimum((prob*bins).astype(int), bins-1)
    total = 0.
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean()*abs(prob[mask].mean() - hit[mask].mean())
    return total


def logistic(z, y):
    """Two-parameter recalibration with a weak ridge toward identity, by damped Newton steps."""
    x = np.column_stack((z, np.ones_like(z)))
    prior = np.array([1., 0.])

    def loss(w):
        m = x @ w
        return (np.logaddexp(0, m) - y*m).sum() + ((w-prior)**2).sum()/2

    w, current = prior.copy(), loss(prior)
    for _ in range(200):
        # The clip only guards against overflow. The probabilities are exactly 0 or 1 there.
        q = 1/(1 + np.exp(-np.clip(x @ w, -500, 500)))
        grad = x.T @ (q-y) + (w-prior)
        step = np.linalg.solve((x*(q*(1-q))[:, None]).T @ x + np.eye(2), grad)
        # Full steps diverge from saturated forecasts, so shorten them until the loss falls enough.
        scale = 1.
        while loss(w - scale*step) > current - 1e-4*scale*(grad @ step) and scale > 1e-12:
            scale /= 2
        if abs(scale*step).max() < 1e-9:
            break
        w = w - scale*step
        current = loss(w)
    require(abs(x.T @ (1/(1 + np.exp(-np.clip(x @ w, -500, 500))) - y) + (w-prior)).max() < 1e-3*len(z),
            "Recalibration did not converge")
    return w


def logit(q):
    q = np.clip(q, 1e-6, 1-1e-6)
    return np.log(q/(1-q))


def tables(study):
    out = defaultdict(list)
    new = "controls", "controls", "P5"
    old = "controls", "horizon", "P5"
    archive = "published", "horizon"

    def name(arm, budget):
        return f"controls/{arm}/{budget}"

    # Capture against P5 at both budgets, on the new and the published maps.
    for split, key in (("new36", new), ("horizon12", old)):
        for label in ("teacher/greedy/0", "teacher/repeat/0"):
            r = study.rate[key + (label,)]
            out["capture"].append(dict(split=split, controller=label.split("/")[1], budget=0,
                                       capture_pct=r.mean(), seed_sd_pp=r.mean(0).std(ddof=1),
                                       map_sd_pp=r.mean(1).std(ddof=1)))
        for arm in ARMS:
            for budget in (SHORT, LONG):
                r = study.rate[key + (name(arm, budget),)]
                out["capture"].append(dict(split=split, controller=arm, budget=budget,
                                           capture_pct=r.mean(), seed_sd_pp=r.mean(0).std(ddof=1),
                                           map_sd_pp=r.mean(1).std(ddof=1)))
        out["capture"].append(dict(split=split, controller="G4", budget=0,
                                   capture_pct=study.g4_rate(key), seed_sd_pp="", map_sd_pp=""))

    def add(question, a, b, key):
        """One paired contrast. Controllers are source/arm/budget labels or G4."""
        parts = [label.split("/") for label in (a, b)]
        x, y = (study.scripted(key) if label == "G4" else study.rate[key + (label,)] for label in (a, b))
        out["contrasts"].append(dict(
            split={"controls": "new36", "horizon": "horizon12"}[key[1]], evader=key[2], question=question,
            source={"controls": "matched", "horizon": "archived"}.get(parts[0][0], parts[0][0]),
            budget=int(parts[0][2]), policy=parts[0][1], reference=parts[1][-2] if len(parts[1]) > 1 else "G4",
            **contrast(x, y)))

    greedy, repeat = "teacher/greedy/0", "teacher/repeat/0"
    for key, budgets in ((new, (SHORT, LONG)), (old, (SHORT, LONG)),
                         (("controls", "controls", "P5eta:0.1"), (LONG,)), (("controls", "controls", "P3"), (LONG,))):
        for budget in budgets:
            for c in CRITICS:
                for a, b, q in ((c+"_kl", c, "teacher"), (c+"_n5_kl", c+"_n5", "teacher"),
                                (c+"_n5", c, "five_step"), (c+"_n5_kl", c+"_kl", "five_step")):
                    add(q, name(a, budget), name(b, budget), key)
            for other in ("qr", "flow"):
                for s in ("", "_n5", "_kl", "_n5_kl"):
                    add("critic", name("hybrid"+s, budget), name(other+s, budget), key)
            for a, b in (("hybrid_fast", "hybrid"), ("hybrid_n5_fast", "hybrid_n5"),
                         ("hybrid_n5_fast", "hybrid_fast"), ("hybrid_n5", "hybrid_fast")):
                add("refresh", name(a, budget), name(b, budget), key)
            for arm in ARMS:
                add("frozen_teacher", name(arm, budget), greedy, key)
                add("repeat_teacher", name(arm, budget), repeat, key)
        if len(budgets) == 2:
            for arm in ARMS:
                add("long_minus_published", name(arm, LONG), name(arm, SHORT), key)
        add("no_learning", greedy, "G4", key)
        add("no_learning", repeat, greedy, key)
    for evader in EVADERS:
        key = archive + (evader,)
        for k in HORIZON:
            add("frozen_teacher", f"horizon/{k}/48", greedy, key)
            add("scripted", f"horizon/{k}/48", "G4", key)
        add("no_learning", greedy, "G4", key)
        add("no_learning", repeat, greedy, key)

    # Layout families, for both splits and both budgets.
    for split, key in (("new36", new), ("horizon12", old)):
        for family in ("maze", "rooms", "open"):
            pick = [m.split("_")[1] == family for m in study.maps[key]]
            for label, controller, budget in ([("greedy", greedy, 0), ("repeat", repeat, 0)]
                                              + [(a, name(a, b), b) for a in ARMS for b in (SHORT, LONG)]):
                r = study.rate[key + (controller,)][pick]
                out["by_family"].append(dict(split=split, family=family, maps=len(r), controller=label,
                                             budget=budget, capture_pct=r.mean()))
            out["by_family"].append(dict(split=split, family=family, maps=sum(pick), controller="G4", budget=0,
                                         capture_pct=study.scripted(key)[pick].mean()))
            # Post hoc: does learning beat the frozen teacher within one family?
            for arm in ARMS:
                for budget in (SHORT, LONG):
                    out["family_contrasts"].append(dict(
                        split=split, family=family, policy=arm, budget=budget, reference="greedy",
                        **contrast(study.rate[key + (name(arm, budget),)][pick], study.rate[key + (greedy,)][pick])))

    # The published contrasts from the archived CUDA episodes, with maps resampled as well.
    cuda = archived_rates()
    for a, b in (("horizon_il", "base"), ("horizon_il", "qr"), ("horizon_il", "flow"),
                 ("nstep", "base"), ("imitate", "base"), ("clock", "base"),
                 ("priority", "base"), ("calibrate", "base"), ("mask", "base"),
                 ("horizon_il", "imitate"), ("horizon_il", "clock_il"), ("nstep", "imitate")):
        out["published_intervals"].append(dict(policy=a, reference=b, **contrast(cuda[a], cuda[b])))

    # How closely this study's CPU code reproduces the published CUDA results.
    key = archive + ("P5",)
    require(sorted(study.maps[key]) == study.maps[key] == sorted(study.maps[old]), "Unexpected map order")
    retrained = dict(base="hybrid", nstep="hybrid_n5", imitate="hybrid_kl", qr="qr", flow="flow")
    for k in HORIZON:
        replay = study.rate[key + (f"horizon/{k}/48",)]
        row = dict(policy=k, archived_pct=cuda[k].mean(), cpu_replay_pct=replay.mean(),
                   largest_cell_gap_pp=abs(replay-cuda[k]).max(), retrained_pct="",
                   retrained_minus_archived_pp="", low_pp="", high_pp="")
        if k in retrained:
            r = study.rate[old + (name(retrained[k], SHORT),)]
            c = contrast(r, cuda[k])
            row.update(retrained_pct=r.mean(), retrained_minus_archived_pp=c["delta_pp"],
                       low_pp=c["low_pp"], high_pp=c["high_pp"])
        out["parity"].append(row)

    # Counts for the demo page: the teachers themselves on the published cases.
    r = study.rate[key + ("teacher/greedy/0",)]
    for m, name_ in enumerate(study.maps[key]):
        for s in range(10):
            out["teacher_by_map_seed"].append(dict(map=name_, seed=s, captures=round(2*r[m, s]), episodes=200))

    # Other evaders. Archived models on their own maps, matched arms on the new maps.
    for evader in EVADERS:
        key = archive + (evader,)
        for label, controller in ([(k, f"horizon/{k}/48") for k in HORIZON]
                                  + [("greedy", "teacher/greedy/0"), ("repeat", "teacher/repeat/0")]):
            r = study.rate[key + (controller,)]
            out["evaders"].append(dict(split="horizon12", evader=evader, controller=label, budget=SHORT,
                                       capture_pct=r.mean(), seed_sd_pp=r.mean(0).std(ddof=1)))
        out["evaders"].append(dict(split="horizon12", evader=evader, controller="G4", budget=0,
                                   capture_pct=study.g4_rate(key), seed_sd_pp=""))
    for evader in ("P5", "P5eta:0.1", "P3"):
        key = "controls", "controls", evader
        for label, controller in ([(a, name(a, LONG)) for a in ARMS]
                                  + [("greedy", "teacher/greedy/0"), ("repeat", "teacher/repeat/0")]):
            r = study.rate[key + (controller,)]
            out["evaders"].append(dict(split="new36", evader=evader, controller=label, budget=LONG,
                                       capture_pct=r.mean(), seed_sd_pp=r.mean(0).std(ddof=1)))
        out["evaders"].append(dict(split="new36", evader=evader, controller="G4", budget=0,
                                   capture_pct=study.g4_rate(key), seed_sd_pp=""))

    calibration(study, out)
    curves(out)
    return out


def calibration(study, out):
    fit = "validation", "validation", "P5"
    jobs = [(k, "horizon12", f"horizon/{k}/48", ("published", "horizon", "P5")) for k in HORIZON[:10]]
    jobs += [(a, "new36", f"controls/{a}/{b}", ("controls", "controls", "P5"))
             for a in ARMS if a.startswith("hybrid") for b in (SHORT, LONG)]
    for label, split, controller, key in jobs:
        prob, hit = study.first[key + (controller,)]
        vp, vh = study.first[fit + (controller,)]
        fixed = np.empty_like(prob)
        for s in range(10):
            w = logistic(logit(vp[:, s].ravel()), vh[:, s].ravel().astype(float))
            fixed[:, s] = 1/(1 + np.exp(-(w[0]*logit(prob[:, s]) + w[1])))
        # Reference forecast: the model's own validation capture rate for every start.
        flat = np.broadcast_to(vh.mean((0, 2))[None, :, None], prob.shape)
        per_seed = lambda q: np.mean([ece(q[:, s].ravel(), hit[:, s].ravel()) for s in range(10)])
        out["calibration"].append(dict(
            split=split, controller=label, budget=int(controller.rsplit("/", 1)[1]),
            observed=hit.mean(), predicted=prob.mean(), recalibrated=fixed.mean(),
            brier=((prob-hit)**2).mean(), brier_recalibrated=((fixed-hit)**2).mean(),
            brier_constant=((flat-hit)**2).mean(), ece=per_seed(prob), ece_recalibrated=per_seed(fixed)))
        if label in ("horizon_il", "nstep", "imitate") or controller.startswith("controls/hybrid_n5_kl/192"):
            for kind, q in (("raw", prob), ("recalibrated", fixed)):
                which = np.minimum((q*10).astype(int), 9)
                for b in range(10):
                    mask = which == b
                    if mask.any():
                        out["reliability"].append(dict(split=split, controller=label, forecast=kind, bin=b,
                                                       episodes=int(mask.sum()), predicted=q[mask].mean(),
                                                       observed=hit[mask].mean()))


def curves(out):
    grid = defaultdict(lambda: np.zeros((6, 10)))
    maps = {}
    with (DATA/"curves.csv").open() as f:
        for r in csv.DictReader(f):
            m = maps.setdefault(r["map"], len(maps))
            grid[r["arm"], int(r["batches"])][m, int(r["seed"])] = 100*int(r["captures"])/int(r["episodes"])
    require(len(maps) == 6, "Expected six validation maps")
    for (arm, batches), r in sorted(grid.items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        out["validation_curves"].append(dict(arm=arm, batches=batches, transitions=2560*batches,
                                             capture_pct=r.mean(), seed_sd_pp=r.mean(0).std(ddof=1)))
    for arm in ARMS:
        for label, a, b in (("published_last_quarter", 32, 48), ("after_published", 48, 192),
                            ("long_last_quarter", 144, 192)):
            c = contrast(grid[arm, b], grid[arm, a])
            out["convergence"].append(dict(arm=arm, window=label, start=a, end=b, **{
                k: c[k] for k in ("delta_pp", "low_pp", "high_pp", "seeds_ahead", "resolved")}))


def text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    for row in rows:
        # The offset sends exact halves the same way on every platform and avoids -0.000.
        w.writerow({k: f"{v+1e-9:.3f}" if isinstance(v, float) else v for k, v in row.items()})
    return buf.getvalue()


def same(old, new):
    """Equal tables, allowing the last printed digit to differ between platforms."""
    a, b = (list(csv.reader(io.StringIO(t))) for t in (old, new))
    if [len(r) for r in a] != [len(r) for r in b] or a[0] != b[0]:
        return False
    return all(x == y or ("." in x and "." in y and abs(float(x)-float(y)) < .0015)
               for r, q in zip(a, b) for x, y in zip(r, q))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    verify()
    for name, rows in tables(Study()).items():
        path = DATA/f"{name}.csv"
        content = text(rows)
        if args.check:
            require(same(path.read_text(), content), f"Stale table {path.name}")
        else:
            path.write_text(content)
        print(("Verified" if args.check else "Wrote"), path.relative_to(ROOT), len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
