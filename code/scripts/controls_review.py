"""Reproduce the retrospective checks made after the matched-control study.

The original episode and table archives are immutable. This script computes
additional sensitivity analyses and summarizes the separate frozen-policy replays
in results/controls/review. NumPy and SciPy suffice for checking the tables.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t

import controls_report as c

ROOT = c.ROOT
OUT = c.DATA / "review"
NEW = ("controls", "controls", "P5")
OLD = ("published", "horizon", "P5")
TEACHER = "teacher/greedy/0"
LONG = c.LONG
FIVE_STEP = ("hybrid_n5", "qr_n5", "flow_n5")
REVIEW_SEED = 20261227


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_rates(path, split=None):
    """Rate matrix (map, seed) built from integer episode counts."""
    with Path(path).open() as stream:
        rows = [r for r in csv.DictReader(stream) if split is None or r["split"] == split]
    maps = sorted({r["map"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    result = {r["policy"]: np.full((len(maps), len(seeds)), np.nan) for r in rows}
    for row in rows:
        target = result[row["policy"]]
        key = maps.index(row["map"]), seeds.index(int(row["seed"]))
        c.require(np.isnan(target[key]), "Duplicate map/seed rate")
        target[key] = 100 * int(row["captures"]) / int(row["episodes"])
    c.require(all(np.isfinite(a).all() for a in result.values()), "Incomplete rate matrix")
    return result


def t_result(mean, se, df):
    if se == 0:
        return mean, mean, float(mean == 0)
    half = t.ppf(.975, df) * se
    return mean - half, mean + half, 2 * t.sf(abs(mean / se), df)


def seed_t(d):
    values = d.mean(0)
    return t_result(values.mean(), values.std(ddof=1) / math.sqrt(len(values)), len(values) - 1)


def components(d):
    """Nonnegative method-of-moments components of a crossed random-effects model."""
    m, n = d.shape
    mean = d.mean()
    map_mean, seed_mean = d.mean(1), d.mean(0)
    residual = d - map_mean[:, None] - seed_mean[None, :] + mean
    error = (residual**2).sum() / ((m - 1) * (n - 1))
    return max(0., map_mean.var(ddof=1) - error / n), max(0., seed_mean.var(ddof=1) - error / m), error


def crossed_t(d):
    """Approximate t interval using crossed ANOVA components and Satterthwaite df."""
    m, n = d.shape
    vm, vs, ve = components(d)
    terms = np.array([vm / m, vs / n, ve / (m * n)])
    var = terms.sum()
    df = (var**2 / np.sum(terms**2 / [m - 1, n - 1, (m - 1) * (n - 1)])) if var else np.inf
    lo, hi, p = t_result(d.mean(), math.sqrt(var), df)
    return lo, hi, p


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adjusted = np.empty_like(ps)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(ps[order] * np.arange(len(ps), 0, -1)))
    return adjusted


def stratified_weights(maps, seeds=10):
    """Keep the observed family-by-boundary composition in every bootstrap draw."""
    groups = defaultdict(list)
    for i, name in enumerate(maps):
        groups[tuple(name.split("_")[1:3])].append(i)
    c.require(len(groups) == 6 and len({len(v) for v in groups.values()}) == 1,
              "Expected six balanced map strata")
    rng = np.random.default_rng(REVIEW_SEED)
    wm = np.zeros((c.DRAWS, len(maps)))
    for key in sorted(groups):
        indices = groups[key]
        n = len(indices)
        wm[:, indices] = rng.multinomial(n, np.full(n, 1 / n), c.DRAWS) / len(maps)
    ws = rng.multinomial(seeds, np.full(seeds, 1 / seeds), c.DRAWS) / seeds
    return wm, ws


def earlier_studies():
    """Matched comparisons in the earlier weaker-teacher and scalar-critic studies."""
    phase2 = paired_rates(ROOT / "results/phase2/by_map_seed.csv")
    four = paired_rates(ROOT / "results/four_way/by_map_seed.csv", "test")
    comparisons = [
        ("phase2", phase2, "warm_qr", "il"),
        ("phase2", phase2, "gnn_warm_qr", "gnn_il"),
        ("four_way", four, "warm_qr", "il"),
        ("four_way", four, "warm_qr", "il_greedy"),
        ("phase2", phase2, "qr", "dqn"),
        ("phase2", phase2, "warm_qr", "warm_dqn"),
        ("phase2", phase2, "gnn_qr", "gnn_dqn"),
        ("phase2", phase2, "gnn_warm_qr", "gnn_warm_dqn"),
    ]
    rows = []
    for study, rates, policy, ref in comparisons:
        a, b = rates[policy], rates[ref]
        d = a - b
        lo, hi = c.interval(d, c.draws(*d.shape))
        slo, shi, _ = seed_t(d)
        rows.append(dict(study=study, policy=policy, reference=ref, maps=len(d), seeds=d.shape[1],
                         policy_pct=a.mean(), reference_pct=b.mean(), delta_pp=d.mean(),
                         pooled_low_pp=lo, pooled_high_pp=hi, seeds_low_pp=slo, seeds_high_pp=shi,
                         seeds_ahead=int((d.mean(0) > 0).sum())))
    return rows


def discounted_value(study, key):
    """Expected discounted capture reward per map and seed, in 0–100 units."""
    return np.array([[100 * np.mean(won * .99**(steps.astype(int) - 1))
                      for won, steps, _ in row] for row in study.steps[key]])


def sensitivities(study):
    rows = []
    for split, key, budget, labels in (
            ("horizon12", OLD, c.SHORT, [(a, f"horizon/{a}/48") for a in c.HORIZON]),
            ("new36", NEW, c.SHORT, [(a, f"controls/{a}/48") for a in c.ARMS]),
            ("new36", NEW, LONG, [(a, f"controls/{a}/192") for a in c.ARMS])):
        teacher = study.rate[key + (TEACHER,)]
        teacher_return = discounted_value(study, key + (TEACHER,))
        weights = stratified_weights(study.maps[key])
        family = []
        for arm, name in labels:
            policy = study.rate[key + (name,)]
            d = policy - teacher
            low, high = c.interval(d, c.draws(*d.shape))
            sl, sh = c.interval(d, weights)
            tl, th, p = crossed_t(d)
            discounted = discounted_value(study, key + (name,)) - teacher_return
            dl, dh = c.interval(discounted, weights)
            family.append(dict(split=split, budget=budget, policy=arm, teacher_pct=teacher.mean(),
                               policy_pct=policy.mean(), delta_pp=d.mean(), pooled_low_pp=low,
                               pooled_high_pp=high, stratified_low_pp=sl, stratified_high_pp=sh,
                               crossed_t_low_pp=tl, crossed_t_high_pp=th, p_crossed_t=p,
                               return_delta_x100=discounted.mean(), return_stratified_low=dl,
                               return_stratified_high=dh))
        for row, p_adj in zip(family, holm([r["p_crossed_t"] for r in family])):
            row["p_holm_family"] = p_adj
        rows.extend(family)
    return rows


def auc(prob, hit):
    prob, hit = prob.ravel(), hit.ravel()
    pos = int(hit.sum())
    neg = len(hit) - pos
    if not pos or not neg:
        return float("nan")
    ranked = rankdata(prob, method="average")
    return (ranked[hit].sum() - pos * (pos + 1) / 2) / (pos * neg)


def forecasts(study):
    """Compare forecasts to feasible validation and hindsight prevalence references."""
    rows = []
    for key, (prob, hit) in sorted(study.first.items()):
        if key[:3] not in (NEW, OLD):
            continue
        _, split, _, name = key
        _, arm, budget = name.split("/")
        _, validation = study.first[("validation", "validation", "P5", name)]
        val_constant = validation.mean((0, 2))[None, :, None]
        test_constant = hit.mean((0, 2))[None, :, None]
        rows.append(dict(split={"controls": "new36", "horizon": "horizon12"}[split],
                         policy=arm, budget=int(budget), predicted=prob.mean(), observed=hit.mean(),
                         brier=((prob - hit)**2).mean(),
                         brier_validation_constant=((val_constant - hit)**2).mean(),
                         brier_test_seed_prevalence=((test_constant - hit)**2).mean(),
                         brier_test_pooled_prevalence=hit.mean() * (1 - hit.mean()),
                         auc_pooled=auc(prob, hit), auc_mean_seed=np.nanmean([
                             auc(prob[:, s], hit[:, s]) for s in range(hit.shape[1])])))
    return rows


def simulated_coverage(m, n, vm, vs, ve, seed, trials=1000, draws=2000):
    """Gaussian crossed-effects sensitivity, not an empirical coverage guarantee."""
    rng = np.random.default_rng(seed)
    wm = rng.multinomial(m, np.full(m, 1 / m), draws) / m
    ws = rng.multinomial(n, np.full(n, 1 / n), draws) / n
    weights = (wm[:, :, None] * ws[:, None, :]).reshape(draws, m * n).T.copy()
    hits = 0
    for start in range(0, trials, 100):
        count = min(100, trials - start)
        d = (rng.normal(0, math.sqrt(vm), (count, m, 1))
             + rng.normal(0, math.sqrt(vs), (count, 1, n))
             + rng.normal(0, math.sqrt(ve), (count, m, n)))
        low, high = np.percentile(d.reshape(count, m * n) @ weights, [2.5, 97.5], axis=1)
        hits += int(((low <= 0) & (high >= 0)).sum())
    return hits / trials


def coverage(study):
    cases = [("synthetic", "original_test", 36, 10, 8.**2, 4.**2, 5.**2)]
    for split, key, labels in (
            ("horizon12", OLD, [(a, f"horizon/{a}/48") for a in c.HORIZON]),
            ("new36", NEW, [(a, f"controls/{a}/192") for a in ("hybrid", "hybrid_n5", "hybrid_n5_kl")])):
        teacher = study.rate[key + (TEACHER,)]
        for arm, label in labels:
            d = study.rate[key + (label,)] - teacher
            cases.append((split, arm, *d.shape, *components(d)))
    rows = []
    for i, (split, label, m, n, vm, vs, ve) in enumerate(cases):
        trials, draws = 1000, 2000
        covered = simulated_coverage(m, n, vm, vs, ve, REVIEW_SEED + i, trials, draws)
        rows.append(dict(split=split, contrast=label, maps=m, seeds=n, sd_map_pp=math.sqrt(vm),
                         sd_seed_pp=math.sqrt(vs), sd_residual_pp=math.sqrt(ve),
                         trials=trials, bootstrap_draws=draws, coverage=covered,
                         monte_carlo_se=math.sqrt(covered * (1 - covered) / trials)))
    return rows


def load_replay(path, split):
    with np.load(path) as f:
        maps, names, steps, won = f["maps"].tolist(), f["names"].tolist(), f["steps"], f["captured"]
        meta = json.loads(str(f["meta"]))
    c.require(meta["split"] == split and meta["source_manifest"] == digest(c.DATA / "SHA256SUMS")
              and meta["teacher_manifest"] == digest(ROOT / "results/phase2/SHA256SUMS")
              and meta["script_sha"] == digest(ROOT / "scripts/controls_review_replay.py"),
              "Replay provenance mismatch")
    expected = (ROOT / "maps/e3/imit_train_set.txt" if split == "train24"
                else ROOT / "maps/controls/test_set.txt")
    inputs = [line.split() for line in expected.read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    expected_maps = [Path(row[0]).stem for row in inputs]
    c.require(maps == expected_maps and len(set(names)) == len(names), "Incomplete replay split")
    with (OUT / "replay_inputs.csv").open() as stream:
        recorded = [row for row in csv.DictReader(stream) if row["split"] == split]
    c.require([row["map"] for row in recorded] == maps, "Incomplete input digests")
    for (maze, starts, _), row in zip(inputs, recorded):
        c.require(row["map_sha"] == digest(ROOT / maze) and row["starts_sha"] == digest(ROOT / starts),
                  f"Changed replay inputs: {maze}")
    c.require(steps.shape == won.shape == (len(maps), len(names), meta["starts_per_map"])
              and won.dtype == bool and (steps >= 1).all() and (steps <= 100).all()
              and ((steps == 100) | won).all(), "Invalid replay episodes")
    matrices = {}
    for arm in ("teacher", *meta["arms"]):
        ids = [names.index(f"{arm}/{seed}") for seed in range(10)]
        matrices[arm] = 100 * won[:, ids].mean(2)
    c.require(10 * len(matrices) == len(names), "Unexpected replay policy")
    return maps, matrices, meta


def training(study):
    _, rates, meta = load_replay(OUT / "training_replay.npz", "train24")
    c.require(set(meta["arms"]) == set(c.ARMS) and meta["repeat_penalty"] == 0
              and meta["starts_per_map"] == 100,
              "Training replay must contain all long-budget arms and the greedy teacher")
    train_teacher = rates["teacher"]
    test_teacher = study.rate[NEW + (TEACHER,)]
    wm, ws = stratified_weights(study.maps[NEW])
    wmp, wsp = c.draws(*test_teacher.shape)
    # A descriptive composition sensitivity additionally redraws training maps.
    # The models remain frozen, so this does not model retraining on new sets.
    rng = np.random.default_rng(REVIEW_SEED + 77)
    wt = rng.multinomial(len(train_teacher), np.full(len(train_teacher), 1 / len(train_teacher)), c.DRAWS) / len(train_teacher)
    wn = rng.multinomial(len(test_teacher), np.full(len(test_teacher), 1 / len(test_teacher)), c.DRAWS) / len(test_teacher)
    w_seed = rng.multinomial(10, np.full(10, .1), c.DRAWS) / 10
    rows = []
    for arm in meta["arms"]:
        train = rates[arm] - train_teacher
        test_policy = study.rate[NEW + (f"controls/{arm}/{LONG}",)]
        test = test_policy - test_teacher
        lo, hi, p = seed_t(train)
        sl, sh = c.interval(test, (wm, ws))
        # Condition on the 24 actual training maps. Resample test maps within strata
        # and use the same seed weights for the training and test difference.
        gap_draws = (ws * (train.mean(0) - wm @ test)).sum(1)
        gl, gh = np.percentile(gap_draws, [2.5, 97.5])
        pl, ph = np.percentile((wsp * (train.mean(0) - wmp @ test)).sum(1), [2.5, 97.5])
        bl, bh = np.percentile((w_seed * (wt @ train - wn @ test)).sum(1), [2.5, 97.5])
        rows.append(dict(policy=arm, maps=len(train), starts_per_map=meta["starts_per_map"],
                         seeds=train.shape[1], train_teacher_pct=train_teacher.mean(),
                         train_policy_pct=rates[arm].mean(), train_delta_pp=train.mean(),
                         train_seed_low_pp=lo, train_seed_high_pp=hi, p_train_seed=p,
                         new36_teacher_pct=test_teacher.mean(), new36_policy_pct=test_policy.mean(),
                         new36_delta_pp=test.mean(), new36_stratified_low_pp=sl,
                         new36_stratified_high_pp=sh, train_minus_new36_pp=train.mean() - test.mean(),
                         gap_test_stratified_low_pp=gl, gap_test_stratified_high_pp=gh,
                         gap_test_pooled_low_pp=pl, gap_test_pooled_high_pp=ph,
                         gap_both_pooled_low_pp=bl, gap_both_pooled_high_pp=bh))
    for row, p_adj in zip(rows, holm([r["p_train_seed"] for r in rows])):
        row["p_train_holm_14"] = p_adj
    return rows


def repeat(study):
    maps, rates, meta = load_replay(OUT / "repeat_replay.npz", "repeat36")
    c.require(set(meta["arms"]) == set(FIVE_STEP) and meta["repeat_penalty"] == 2.
              and meta["starts_per_map"] == 100,
              "Repeat replay must contain the three five-step arms and teacher")
    weights = stratified_weights(maps)
    teacher = rates["teacher"]
    recorded_teacher = study.rate[NEW + ("teacher/repeat/0",)]
    rows = []
    for arm in meta["arms"]:
        d = rates[arm] - teacher
        low, high = c.interval(d, c.draws(*d.shape))
        sl, sh = c.interval(d, weights)
        tl, th, p = crossed_t(d)
        rows.append(dict(policy=arm, maps=len(d), starts_per_map=meta["starts_per_map"],
                         teacher_pct=teacher.mean(), archival_teacher_pct=recorded_teacher.mean(),
                         policy_pct=rates[arm].mean(), delta_pp=d.mean(),
                         pooled_low_pp=low, pooled_high_pp=high,
                         stratified_low_pp=sl, stratified_high_pp=sh,
                         crossed_t_low_pp=tl, crossed_t_high_pp=th, p_crossed_t=p))
    for row, p_adj in zip(rows, holm([r["p_crossed_t"] for r in rows])):
        row["p_holm_3"] = p_adj
    return rows


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})
    return out.getvalue()


def same(existing, actual):
    a, b = list(csv.DictReader(io.StringIO(existing))), list(csv.DictReader(io.StringIO(actual)))
    if len(a) != len(b):
        return False
    for r, s in zip(a, b):
        if list(r) != list(s):
            return False
        for key in r:
            if r[key] == s[key]:
                continue
            try:
                if not math.isclose(float(r[key]), float(s[key]), rel_tol=0., abs_tol=0.00000101):
                    return False
            except ValueError:
                return False
    return True


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    c.verify()
    manifest = [line.split(maxsplit=1) for line in (OUT / "SHA256SUMS").read_text().splitlines()]
    c.require({name for _, name in manifest} == {"training_replay.npz", "repeat_replay.npz", "replay_inputs.csv"}
              and len(manifest) == 3, "Incomplete replay manifest")
    for expected, name in manifest:
        c.require(digest(OUT / name) == expected, f"Changed replay: {name}")
    study = c.Study()
    for name, rows in (("earlier_studies", earlier_studies()), ("sensitivity", sensitivities(study)),
                       ("calibration", forecasts(study)), ("interval_coverage", coverage(study)),
                       ("training", training(study)), ("repeat", repeat(study))):
        path, expected = OUT / f"{name}.csv", csv_text(rows)
        if args.check:
            c.require(same(path.read_text(), expected), f"Stale review table {path}")
        else:
            path.write_text(expected)
        print(("Verified" if args.check else "Wrote"), path.relative_to(ROOT), len(rows), "rows")


if __name__ == "__main__":
    main()
