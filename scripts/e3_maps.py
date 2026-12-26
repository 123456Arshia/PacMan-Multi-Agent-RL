#!/usr/bin/env python3
"""Build the E3 map sets (maps/e3/README.md); run with python3 -I from anywhere.

  python3 -I scripts/e3_maps.py [--bin build/maps/src/app] [--threads 2] [--work DIR]

Stages (each is idempotent: an existing output must equal what the stage would write):
  1. generated maps: for each split (train, val, test) and (family, border), candidates from
     scripts/gen_maps.py with the split's seed range, in seed order, filtered by pm_mapcheck
     (k = 2 feasibility: every protocol-R start forced, or >= 99.9 %, and max forced time <= 90);
     the first passing candidates are copied to maps/e3/<split>/ (byte-identical to the generator).
  2. borderless versions of the six handcrafted maps: maps/test_borderless/<name>_wrap.txt (outer
     wall opened at up to two tunnel rows and two tunnel columns, see wrap_version()), checked with
     the same filter (kept as descriptive test maps if they fail).
  3. P5 golden files configs/p5_<name>.txt for every kept map (pm_ptable --build; existing files
     are verified) and a check that pm_ptable's table hash equals pm_mapcheck's.
  4. start sets (protocol R, k = 2) from dedicated streams with pm_starts --map:
     maps/e3/starts/<name>_val.txt (200 starts, stream startset-e3-val-<name>) for validation maps,
     maps/e3/starts/<name>_test.txt (500 starts, stream startset-e3-test-<name>) for test maps.
  5. lists: maps/e3/train_maps.txt (maps_file), maps/e3/val_set.txt and maps/e3/test_set.txt
     ('<map> <starts> P5'), maps/e3/CANDIDATES.tsv (every candidate with its filter result) and
     maps/e3/STATS.tsv (every kept map: split, family, border, graph and forced-time statistics).
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = ("maze", "rooms", "open")
BORDERS = ("yes", "no")
# split -> (first seed, maps kept per (family, border)); seed ranges are disjoint (1000 wide).
SPLITS = {"train": (1001, 4), "val": (2001, 1), "test": (3001, 1)}
SEED_RANGE = 999
HANDCRAFTED = ("loops_a", "loops_b", "branch_a", "vendored", "arena_pillars", "choke_rooms")
MAX_T, MIN_FORCED = 90, 0.999
N_VAL, N_TEST = 200, 500
ROWS, COLS = 20, 29


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


def run(cmd, **kw) -> str:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"e3_maps: command failed ({r.returncode}): {' '.join(cmd)}")
    return r.stdout


def write_if_new(path: str, text: str) -> None:
    """Writes `text`, or checks an existing file is identical (frozen outputs)."""
    if os.path.exists(path):
        with open(path, newline="") as f:
            if f.read() == text:
                return
        raise SystemExit(f"e3_maps: {rel(path)} exists with other contents (delete it to rebuild)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(text)


def gen_name(family: str, border: str, seed: int) -> str:
    return f"{family}_{'b' if border == 'yes' else 'nb'}_s{seed:04d}"


class Checker:
    """pm_mapcheck results, cached in <work>/mapcheck.tsv keyed by the map path (delete the work
    directory after changing the generator or pm_mapcheck)."""

    def __init__(self, bin_dir: str, threads: int, work: str):
        self.exe = os.path.join(bin_dir, "pm_mapcheck")
        self.threads = threads
        self.cache_path = os.path.join(work, "mapcheck.tsv")
        self.cache = {}
        if os.path.exists(self.cache_path):
            with open(self.cache_path) as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    self.cache[row["file"]] = row

    def check(self, path: str) -> dict:
        key = rel(path)
        if key in self.cache:
            return self.cache[key]
        out = run([self.exe, "--map", key, "--threads", str(self.threads), "--max-T", str(MAX_T),
                   "--min-forced", str(MIN_FORCED)])
        row = next(csv.DictReader(io.StringIO(out), delimiter="\t"))
        self.cache[key] = row
        new = not os.path.exists(self.cache_path)
        with open(self.cache_path, "a", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter="\t", lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"  {row['map']:<22} n={row['n']:>3} forced={float(row['prot_forced_frac']):.4f} "
              f"max_T={row['max_T']:>3} build={row['build_s']}s pass={row['pass']} "
              f"{row['reason'] if row['pass'] == '0' else ''}", flush=True)
        return row


# ------------------------------------------------------------------ stage 1: generated maps


def generated_maps(checker: Checker, work: str):
    """Returns (candidates, kept): lists of dicts with split/family/border/seed/path/check."""
    candidates, kept = [], []
    for split, (seed0, need) in SPLITS.items():
        for family in FAMILIES:
            for border in BORDERS:
                print(f"{split} {family} border={border}", flush=True)
                got = 0
                seed = seed0
                while got < need:
                    if seed >= seed0 + SEED_RANGE:
                        raise SystemExit(f"e3_maps: seed range of {split} exhausted")
                    name = gen_name(family, border, seed)
                    cand = os.path.join(work, "candidates", split, name + ".txt")
                    if not os.path.exists(cand):
                        os.makedirs(os.path.dirname(cand), exist_ok=True)
                        r = subprocess.run(
                            [sys.executable, "-I", os.path.join(ROOT, "scripts", "gen_maps.py"),
                             "--family", family, "--border", border, "--seed", str(seed),
                             "--out", cand], cwd=ROOT, capture_output=True, text=True)
                        if r.returncode != 0:  # dropped by the generator (no valid layout)
                            candidates.append({"split": split, "family": family, "border": border,
                                               "seed": seed, "name": name, "pass": "0",
                                               "reason": "generator: " + r.stderr.strip(),
                                               "selected": "0"})
                            seed += 1
                            continue
                    row = checker.check(cand)
                    sel = row["pass"] == "1"
                    candidates.append({"split": split, "family": family, "border": border,
                                       "seed": seed, "name": name, "pass": row["pass"],
                                       "reason": row["reason"], "selected": "1" if sel else "0",
                                       "check": row})
                    if sel:
                        dest = os.path.join(ROOT, "maps", "e3", split, name + ".txt")
                        with open(cand, newline="") as f:
                            write_if_new(dest, f.read())
                        kept.append({"split": split, "family": "F_" + family, "border": border,
                                     "seed": str(seed), "name": name, "path": dest, "check": row})
                        got += 1
                    seed += 1
    return candidates, kept


# ------------------------------------------------------------------ stage 2: borderless handcrafted


def read_grid(path: str):
    with open(path) as f:
        lines = f.read().split("\n")
    return [list(lines[r].rstrip("\r")) for r in range(ROWS)], lines[ROWS:]


def is_free(ch: str, vendored: bool) -> bool:
    return ch != "1" and not (vendored and ch in "23g")


def pick(cands, centre: float, count: int = 2):
    """Up to `count` indices from cands nearest to `centre` (ties: smaller index first), at least
    2 apart so two tunnels are never side by side."""
    out = []
    for c in sorted(cands, key=lambda x: (abs(x - centre), x)):
        if all(abs(c - o) >= 2 for o in out):
            out.append(c)
        if len(out) == count:
            break
    return sorted(out)


def wrap_version(name: str):
    """The borderless version of a handcrafted map: open the outer wall at up to two tunnel rows
    (both (r, 0) and (r, 28) made free, where (r, 1) and (r, 27) are free) and up to two tunnel
    columns ((0, c) and (19, c), where (1, c) and (18, c) are free), chosen nearest the middle row
    9.5 / column 14 and at least 2 apart. Each opening is a 1-cell tunnel mouth: the two mouths are
    joined by the simulator's wrap edge. Everything else is unchanged (corners stay walls)."""
    grid, _ = read_grid(os.path.join(ROOT, "maps", name + ".txt"))
    text = "".join("".join(r) for r in grid)
    vendored = all(ch in text for ch in "23g")
    rows = [r for r in range(1, ROWS - 1)
            if is_free(grid[r][1], vendored) and is_free(grid[r][COLS - 2], vendored)]
    cols = [c for c in range(1, COLS - 1)
            if is_free(grid[1][c], vendored) and is_free(grid[ROWS - 2][c], vendored)]
    tr, tc = pick(rows, (ROWS - 1) / 2), pick(cols, (COLS - 1) / 2)
    for r in tr:
        grid[r][0] = grid[r][COLS - 1] = "0"
    for c in tc:
        grid[0][c] = grid[ROWS - 1][c] = "0"
    body = "\n".join("".join(r) for r in grid) + "\n"
    body += (f"# borderless version of maps/{name}.txt (scripts/e3_maps.py wrap_version): outer "
             f"wall opened at tunnel rows {','.join(map(str, tr)) or '-'} and tunnel columns "
             f"{','.join(map(str, tc)) or '-'}; moving off an edge re-enters on the opposite "
             f"edge\n")
    return body, tr, tc


def borderless_maps(checker: Checker):
    kept = []
    for name in HANDCRAFTED:
        body, tr, tc = wrap_version(name)
        dest = os.path.join(ROOT, "maps", "test_borderless", name + "_wrap.txt")
        write_if_new(dest, body)
        print(f"{name}_wrap: tunnel rows {tr} cols {tc}", flush=True)
        row = checker.check(dest)
        kept.append({"split": "test_borderless", "family": "handcrafted", "border": "no",
                     "seed": "-", "name": name + "_wrap", "path": dest, "check": row})
    return kept


def handcrafted_maps(checker: Checker):
    kept = []
    for name in HANDCRAFTED:
        print(name, flush=True)
        path = os.path.join(ROOT, "maps", name + ".txt")
        kept.append({"split": "test_handcrafted", "family": "handcrafted", "border": "yes",
                     "seed": "-", "name": name, "path": path, "check": checker.check(path)})
    return kept


# ------------------------------------------------------------------ stages 3-5


def goldens(bin_dir: str, threads: int, maps) -> None:
    exe = os.path.join(bin_dir, "pm_ptable")
    for m in maps:
        out = run([exe, "--map", rel(m["path"]), "--build", "--threads", str(threads),
                   "--golden-dir", os.path.join(ROOT, "configs")])
        h = out.split("hash=")[1].split()[0]
        if h != m["check"]["table_sha256"]:
            raise SystemExit(f"e3_maps: {m['name']}: pm_ptable hash {h} differs from pm_mapcheck")
        status = "wrote" if "wrote" in out else ("OK" if "  OK " in out else "?")
        print(f"  p5_{m['name']}.txt {status}", flush=True)
        if status == "?":
            raise SystemExit(f"e3_maps: pm_ptable: {out}")


def starts(bin_dir: str, maps) -> None:
    exe = os.path.join(bin_dir, "pm_starts")
    for m in maps:
        if m["split"] == "train":
            continue
        kind, count = ("val", N_VAL) if m["split"] == "val" else ("test", N_TEST)
        out = os.path.join(ROOT, "maps", "e3", "starts", f"{m['name']}_{kind}.txt")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        stream = f"startset-e3-{kind}-{m['name']}"
        purpose = (f"E3 {kind}: protocol R, stream {stream} seed 0 index draw, k=2, {count} "
                   f"starts (pm_starts --map)")
        args = [exe, "--map", rel(m["path"]), "--stream", stream, "--out", rel(out), "--k", "2",
                "--count", str(count), "--purpose", purpose]
        print("  " + run(args).strip(), flush=True)
        run(args + ["--verify"])
        m["starts"] = out


STAT_COLS = ["n", "edges", "cycle_rank", "dead_ends", "junctions", "wrap_edges", "diameter",
             "all_forced_frac", "prot_valid", "prot_forced", "prot_forced_frac", "mean_T",
             "median_T", "p90_T", "max_T", "sweeps", "build_s", "table_mb", "pass", "reason",
             "table_sha256"]


def write_lists(candidates, maps) -> None:
    e3 = os.path.join(ROOT, "maps", "e3")
    train = [m for m in maps if m["split"] == "train"]
    write_if_new(os.path.join(e3, "train_maps.txt"),
                 "# E3 training maps (maps_file): 4 per (family, border), scripts/e3_maps.py\n" +
                 "".join(rel(m["path"]) + "\n" for m in train))
    write_if_new(os.path.join(e3, "val_set.txt"),
                 "# E3 validation (val_set): <map> <starts> <opponent>, scripts/e3_maps.py\n" +
                 "".join(f"{rel(m['path'])} {rel(m['starts'])} P5\n"
                         for m in maps if m["split"] == "val"))
    write_if_new(os.path.join(e3, "test_set.txt"),
                 "# E3 held-out test maps: <map> <starts> <opponent>, scripts/e3_maps.py.\n"
                 "# In-family (generated, unseen seeds), the six handcrafted maps and their "
                 "borderless versions.\n" +
                 "".join(f"{rel(m['path'])} {rel(m['starts'])} P5\n"
                         for m in maps if m["split"].startswith("test")))
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(["split", "family", "border", "seed", "name", "pass", "selected", "reason", "n",
                "prot_forced_frac", "max_T", "build_s"])
    for c in candidates:
        ch = c.get("check", {})
        w.writerow([c["split"], "F_" + c["family"], c["border"], c["seed"], c["name"], c["pass"],
                    c["selected"], c["reason"], ch.get("n", ""), ch.get("prot_forced_frac", ""),
                    ch.get("max_T", ""), ch.get("build_s", "")])
    write_if_new(os.path.join(e3, "CANDIDATES.tsv"), buf.getvalue())
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(["split", "family", "border", "seed", "name", "file"] + STAT_COLS)
    for m in maps:
        w.writerow([m["split"], m["family"], m["border"], m["seed"], m["name"], rel(m["path"])] +
                   [m["check"][k] for k in STAT_COLS])
    write_if_new(os.path.join(e3, "STATS.tsv"), buf.getvalue())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build", "maps", "src", "app"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--work", default=os.path.join(ROOT, "build", "maps", "e3_work"),
                    help="candidate maps and the pm_mapcheck cache (not committed)")
    args = ap.parse_args(argv)
    os.makedirs(args.work, exist_ok=True)
    checker = Checker(os.path.abspath(args.bin), args.threads, args.work)
    print("== stage 1: generated maps", flush=True)
    candidates, kept = generated_maps(checker, args.work)
    print("== stage 2: handcrafted maps and borderless versions", flush=True)
    kept += handcrafted_maps(checker) + borderless_maps(checker)
    print("== stage 3: P5 golden files", flush=True)
    goldens(os.path.abspath(args.bin), args.threads, kept)
    print("== stage 4: start sets", flush=True)
    starts(os.path.abspath(args.bin), kept)
    print("== stage 5: lists and statistics", flush=True)
    write_lists(candidates, kept)
    for split in ("train", "val", "test", "test_handcrafted", "test_borderless"):
        ms = [m for m in kept if m["split"] == split]
        npass = sum(m["check"]["pass"] == "1" for m in ms)
        print(f"  {split}: {len(ms)} maps ({npass} pass the filter)")
    print(f"  candidates: {len(candidates)} generated, "
          f"{sum(c['pass'] != '1' for c in candidates)} failed the filter")
    return 0


if __name__ == "__main__":
    sys.exit(main())
