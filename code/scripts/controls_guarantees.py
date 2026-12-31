#!/usr/bin/env python3
"""Compare guaranteed capture against P5 with guaranteed capture against any evader.

For every eligible start of a map, src/exact/sim_table.hpp gives the smallest number of
simultaneous moves within which some deterministic pursuit is certain to capture. The
"P5" table lets the evader pick only moves P5 might play. The "any" table lets it pick
every legal move. The oracle used throughout this repository is the P5 version, so its
100% capture describes a best response to P5 and not a solution of the pursuit game.

A start without an "any" guarantee can still end in capture. No deterministic plan can
promise it against an evader that anticipates the pursuers.

--build needs the pm_oracle binary (about 2 seconds per map and core). --check only
verifies the committed table against the map files and the frozen solver statistics.
"""
import argparse
import csv
import hashlib
import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/controls/guarantees.csv"
SPLITS = ("horizon", "controls")


def stats(split):
    with (ROOT/"maps"/split/"STATS.csv").open() as f:
        return list(csv.DictReader(f))


def solve(split, row):
    name = row["map"]
    maze = ROOT/"maps"/split/"test"/f"{name}.txt"
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/"stats.tsv"
        subprocess.run([ROOT/"build/imit/src/app/pm_oracle", "--map", maze, "--threads", "1",
                        "--golden-dir", ROOT/"configs", "--cache", tmp, "--stats-out", out],
                       check=True, capture_output=True, cwd=ROOT)
        with out.open() as f:
            r, = csv.DictReader(f, delimiter="\t")
    return dict(split=split, map=name, family=row["family"], border=row["border"],
                map_sha256=hashlib.sha256(maze.read_bytes()).hexdigest(), starts=r["prot_tuples"],
                p5_guaranteed=r["Tp5_prot_forced_n"], p5_max_moves=r["Tp5_prot_maxT"],
                any_guaranteed=r["Tall_prot_forced_n"], any_max_moves=r["Tall_prot_maxT"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", action="store_true")
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.build:
        tasks = [(s, r) for s in SPLITS for r in stats(s)]
        with ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(lambda t: solve(*t), tasks))
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        DEST.write_text(buf.getvalue())
    with DEST.open() as f:
        rows = list(csv.DictReader(f))
    known = {r["map"]: r for s in SPLITS for r in stats(s)}
    if [r["map"] for r in rows] != list(known):
        raise SystemExit("Wrong maps in guarantees.csv")
    for r in rows:
        ref = known[r["map"]]
        path = ROOT/"maps"/r["split"]/"test"/f"{r['map']}.txt"
        if (hashlib.sha256(path.read_bytes()).hexdigest() != r["map_sha256"]
                or r["starts"] != ref["prot_tuples"] or r["p5_guaranteed"] != ref["Tp5_prot_forced_n"]
                or r["p5_max_moves"] != ref["Tp5_prot_maxT"]
                or not 0 <= int(r["any_guaranteed"]) <= int(r["p5_guaranteed"])):
            raise SystemExit(f"Inconsistent guarantee for {r['map']}")
    for s in SPLITS:
        for family in ("maze", "rooms", "open", None):
            rs = [r for r in rows if r["split"] == s and family in (None, r["family"])]
            n = sum(int(r["starts"]) for r in rs)
            p5, every = (sum(int(r[k]) for r in rs) for k in ("p5_guaranteed", "any_guaranteed"))
            print(f"{s:<9}{family or 'all':<6} {n:>12,} starts  P5 {p5/n:7.2%}  any evader {every/n:7.2%}")


if __name__ == "__main__":
    main()
