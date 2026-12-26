"""Write the manuscript's result tables from the committed matched-controls tables.

Run python3 scripts/paper_tables.py after controls_report.py, or add --check to compare
with the files in paper/tables. Standard library only.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controls"
OUT = ROOT / "paper/tables"
CRITICS = (("hybrid", "Hybrid"), ("qr", "QR-DQN"), ("flow", "Flow matching"))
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
    """Bold marks a two-way interval that excludes zero."""
    text = number(r["delta_pp"])
    text = text if text.startswith("-") or text == "0.0" else "+" + text
    return f"$\\mathbf{{{text}}}$" if r["resolved"] == "1" else f"${text}$"


def benchmark():
    old, new = rows("published_intervals"), rows("contrasts")
    key = dict(split="horizon12", evader="P5", question="frozen_teacher", source="archived")
    lines = [(f"Primary policy $-$ {label}", pick(old, policy="horizon_il", reference=k))
             for k, label in (("base", "original hybrid"), ("qr", "QR-DQN"), ("flow", "flow matching"),
                              ("imitate", "teacher penalty alone"))]
    lines += [("Time input $-$ original hybrid", pick(old, policy="clock", reference="base")), None]
    lines += [(f"{label} $-$ frozen teacher", pick(new, policy=k, **key))
              for k, label in (("horizon_il", "Primary policy"), ("imitate", "Teacher penalty"),
                               ("nstep", "Five-step targets"), ("qr", "QR-DQN"), ("flow", "Flow matching"),
                               ("base", "Original hybrid"))]
    return ["\\hline" if x is None else
            f"{x[0]} & {gap(x[1])} & {interval(x[1], 'seeds_')} & {interval(x[1])}\\\\" for x in lines]


def capture():
    rates, evaders = rows("capture"), rows("evaders")

    def cells(controller, short, long):
        out = []
        for budget in (short, long):
            if budget is None:
                out.append("")
                continue
            r = pick(rates, split="new36", controller=controller, budget=budget)
            out.append(number(r["capture_pct"]) + (f" ({number(r['seed_sd_pp'])})" if r["seed_sd_pp"] else ""))
        for evader in ("P5eta:0.1", "P3"):
            out.append(number(pick(evaders, split="new36", controller=controller, evader=evader)["capture_pct"]))
        return " & ".join(out) + "\\\\"

    lines = [f"Frozen teacher & {cells('greedy', 0, None)}", f"Frozen teacher, repeat penalty & {cells('repeat', 0, None)}",
             f"Scripted G4 team & {cells('G4', 0, None)}"]
    for critic, label in CRITICS:
        lines.append("\\hline")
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
            lines.append("\\hline")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}}\\\\")
        for critic, label in CRITICS:
            cells = [pick(table, split="new36", evader="P5", question=question, budget=b,
                          policy=critic+pairs[0], reference=critic+pairs[1]) for b in (48, 192)]
            lines.append(f"\\quad {label} & " + " & ".join(f"{gap(r)} & {interval(r)}" for r in cells) + "\\\\")
    return lines


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    for name, make in (("benchmark", benchmark), ("capture", capture), ("interventions", interventions)):
        path = OUT/f"{name}.tex"
        content = "% Written by scripts/paper_tables.py\n" + "\n".join(make()) + "\n"
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"Stale {path.relative_to(ROOT)}, run python3 scripts/paper_tables.py")
        else:
            path.write_text(content)
        print("Verified" if args.check else "Wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
