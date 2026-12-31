"""Write the manuscript's result tables from the committed matched-controls tables.

Run python3 scripts/paper_tables.py to write build/paper/tables, or add --check to
verify the regenerated tables in memory against the paper's original table hashes.
Standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

from pursuit_figure import array
from replay_provenance import verify_files, verify_summary, verify_training

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controls"
OUT = ROOT / "build/paper/tables"
# SHA-256 of the UTF-8 LaTeX inputs used for paper.pdf, including the trailing newline.
TABLE_SHA256 = {
    "benchmark": "53df67d555f1ce9645d81d296d4ecd9a51014387b51babaaa78ca7c4d23b7e55",
    "capture": "86f0de613d0b0dccc941814aec000f051ed1c7363b7084f7e062a099e231ec01",
    "forecasts": "d9d260851dfae90d75680a76385e695f2a1df1546904dd4979ff1ebb26725408",
    "interventions": "5c8443be8cb5937599e0ec2ba9506d89f68f1be734c2c33bfc7a5de579c78a56",
    "known_new": "d9c3d153ec5a2a81c1493f94df44fff05e8bb08b799f86f47e960b338e0aa573",
    "training": "1c8ee43bc60f15af7ad6b2295a53f7176938dfe5b8f1295cb2b50509b5f01e63",
}
CRITICS = (("hybrid", "Hybrid"), ("qr", "QR-DQN"), ("flow", "Grid flow"))
CHANGES = (("", "no change"), ("_n5", "five-step targets"), ("_kl", "teacher penalty"), ("_n5_kl", "both"))


def rows(name):
    with (DATA/f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def pick(table, **want):
    found = [r for r in table if all(r[k] == str(v) for k, v in want.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one row for {want}, found {len(found)}")
    return found[0]


def number(value):
    """One decimal with a true minus sign."""
    text = f"{float(value):.1f}"
    return "0.0" if text == "-0.0" else text


def interval(r, prefix=""):
    return f"$[{number(r[prefix+'low_pp'])}, {number(r[prefix+'high_pp'])}]$"


def gap(r):
    """Signed percentage-point difference, rounded to one decimal."""
    text = number(r["delta_pp"])
    text = text if text.startswith("-") or text == "0.0" else "+" + text
    return f"${text}$"


def benchmark():
    old, new = rows("published_intervals"), rows("contrasts")
    key = dict(split="horizon12", evader="P5", question="frozen_teacher", source="archived")
    lines = [(f"Primary policy $-$ {label}", pick(old, policy="horizon_il", reference=k))
             for k, label in (("base", "original hybrid"), ("qr", "QR-DQN"), ("flow", "Grid flow"),
                              ("imitate", "teacher penalty alone"))]
    lines += [("Time input $-$ original hybrid", pick(old, policy="clock", reference="base")), None]
    lines += [(f"{label} $-$ frozen teacher", pick(new, policy=k, **key))
              for k, label in (("horizon_il", "Primary policy"), ("imitate", "Teacher penalty"),
                               ("nstep", "Five-step targets"), ("qr", "QR-DQN"), ("flow", "Grid flow"),
                               ("base", "Original hybrid"))]
    return ["\\midrule" if x is None else
            f"{x[0]} & {gap(x[1])} & {interval(x[1], 'seeds_')} & {interval(x[1])}\\\\" for x in lines]


def capture():
    rates, evaders = rows("capture"), rows("evaders")

    def cells(controller, short, long):
        out = []
        budgets = (short,) if long is None else (short, long)
        for budget in budgets:
            r = pick(rates, split="new36", controller=controller, budget=budget)
            out.append(number(r["capture_pct"]) + (f" ({number(r['seed_sd_pp'])})" if r["seed_sd_pp"] else ""))
        if long is None:
            out[0] = rf"\multicolumn{{2}}{{c}}{{{out[0]}}}"
        for evader in ("P5eta:0.1", "P3"):
            out.append(number(pick(evaders, split="new36", controller=controller, evader=evader)["capture_pct"]))
        return " & ".join(out) + "\\\\"

    # This bound is for all eligible starts against P5, independent of training budget.
    bounds = [r for r in rows("guarantees") if r["split"] == "controls"]
    if (len(bounds) != 36 or len({r["map"] for r in bounds}) != 36
            or any(not 0 < int(r["starts"]) == int(r["p5_guaranteed"])
                   or not 0 < int(r["p5_max_moves"]) <= 100 for r in bounds)):
        raise ValueError("Expected guaranteed capture within 100 moves on all 36 P5 maps")
    lines = [r"Exact solver (guarantee) & \multicolumn{2}{c}{100.0} & -- & --\\",
             f"Frozen teacher & {cells('greedy', 0, None)}", f"Frozen teacher, repeat penalty & {cells('repeat', 0, None)}",
             f"Scripted G4 team & {cells('G4', 0, None)}"]
    for critic, label in CRITICS:
        lines.append("\\midrule")
        lines += [f"{label}, {name} & {cells(critic+suffix, 48, 192)}" for suffix, name in CHANGES]
        if critic == "hybrid":
            lines += [f"{label}, fast refresh & {cells('hybrid_fast', 48, 192)}",
                      f"{label}, five-step, fast refresh & {cells('hybrid_n5_fast', 48, 192)}"]
    return lines


def interventions():
    table = rows("contrasts")
    lines = []
    for question, title, pairs in (
            ("teacher", "Teacher penalty with one-step targets", ("_kl", "")),
            ("teacher", "Teacher penalty with five-step targets", ("_n5_kl", "_n5")),
            ("five_step", "Five-step targets without the penalty", ("_n5", "")),
            ("five_step", "Five-step targets with the penalty", ("_n5_kl", "_kl"))):
        if lines:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for critic, label in CRITICS:
            cells = [pick(table, split="new36", evader="P5", question=question, budget=b,
                          policy=critic+pairs[0], reference=critic+pairs[1]) for b in (48, 192)]
            lines.append(f"\\quad {label} & " + " & ".join(f"{gap(r)} & {interval(r)}" for r in cells) + "\\\\")
    return lines


def checked_training():
    """Check the replay and both sides of the comparison before producing any tables."""
    arms = [critic + suffix for critic, _ in CRITICS for suffix, _ in CHANGES]
    arms += ["hybrid_fast", "hybrid_n5_fast"]
    with zipfile.ZipFile(DATA / "review/training_replay.npz") as replay:
        maps, names, won = (array(replay, key) for key in ("maps", "names", "captured"))
        verify_training(ROOT, arms, json.loads(array(replay, "meta")[0]), maps, names)
    verify_files(DATA, ("episodes.npz", *(f"models/seed{s}.pt" for s in range(10))))
    if len(won) != len(maps) * len(names) * 100 or max(won) > 1:
        raise ValueError("Invalid training replay captures")

    # Flattened [map, model/seed, start]. With 100 starts, counts are percentages.
    by_seed = {}
    for i, name in enumerate(names):
        counts = [sum(won[j:j+100]) for j in range(i*100, len(won), len(names)*100)]
        by_seed[name] = statistics.mean(counts)
    known = {k: statistics.mean(by_seed[f"{k}/{s}"] for s in range(10)) for k in ("teacher", *arms)}
    rates = rows("capture")
    new = {}
    for k in known:
        controller, budget = ("greedy", 0) if k == "teacher" else (k, 192)
        rate = pick(rates, split="new36", controller=controller, budget=budget)
        # Three decimal places identify the exact count among 36,000 games.
        new[k] = round(float(rate["capture_pct"]) * 360) / 360
    table = rows("review/training")
    verify_summary(table, arms, known, new)
    sensitivity = rows("review/sensitivity")
    adjusted = 0.
    for i, row in enumerate(sorted(table, key=lambda r: float(r["p_train_seed"]))):
        k = row["policy"]
        # Recheck the Holm significance marks. The input p-values have six decimal places.
        adjusted = min(1., max(adjusted, (len(table) - i) * float(row["p_train_seed"])))
        if not math.isclose(float(row["p_train_holm_14"]), adjusted, abs_tol=(len(table) + 1) * 5e-7):
            raise ValueError(f"Stale review/training.csv Holm adjustment for {k}")
        gains = [by_seed[f"{k}/{s}"] - by_seed[f"teacher/{s}"] for s in range(10)]
        half = 2.2621571628540993 * statistics.stdev(gains) / math.sqrt(10)
        other = pick(sensitivity, split="new36", policy=k, budget=192)
        for side, offset in (("low", -half), ("high", half)):
            if (not math.isclose(float(row[f"train_seed_{side}_pp"]), statistics.mean(gains) + offset, abs_tol=1e-6)
                    or row[f"new36_stratified_{side}_pp"] != other[f"stratified_{side}_pp"]):
                raise ValueError(f"Stale review/training.csv interval for {k}")
    return table


def training():
    table = checked_training()
    teacher = table[0]
    lines = [f"Frozen GNN teacher & {number(teacher['train_teacher_pct'])} & -- & --\\\\"]

    def signed(value):
        v = number(value)
        return "+" + v if float(v) > 0 else v

    def effect(row, value, low, high, star=False):
        mark = "^{*}" if star else ""
        return f"${signed(row[value])}{mark}\\ [{number(row[low])}, {number(row[high])}]$"

    for critic, label in CRITICS:
        entries = [(critic+suffix, label + ", " + name) for suffix, name in CHANGES]
        if critic == "hybrid":
            entries += [("hybrid_fast", "Hybrid, fast refresh"),
                        ("hybrid_n5_fast", "Hybrid, five-step, fast")]
        lines.append("\\midrule")
        for arm, name in entries:
            row = pick(table, policy=arm)
            train = effect(row, "train_delta_pp", "train_seed_low_pp", "train_seed_high_pp",
                           float(row["p_train_holm_14"]) < .05)
            new = effect(row, "new36_delta_pp", "new36_stratified_low_pp", "new36_stratified_high_pp")
            lines.append(f"{name} & {number(row['train_policy_pct'])} & {train} & {new}\\\\")
    return lines


def output_table(name, content, check):
    data = content.encode("utf-8")
    if check:
        if hashlib.sha256(data).hexdigest() != TABLE_SHA256[name]:
            raise ValueError(f"Regenerated {name} table differs from the paper")
        print("Verified paper table", name)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}.tex"
        path.write_bytes(data)
        print("Wrote", path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    outputs = {}
    for name, make in (("benchmark", benchmark), ("capture", capture),
                       ("interventions", interventions), ("training", training)):
        outputs[name] = "% Written by scripts/paper_tables.py\n" + "\n".join(make()) + "\n"
    for name, content in outputs.items():
        output_table(name, content, args.check)


if __name__ == "__main__":
    main()
