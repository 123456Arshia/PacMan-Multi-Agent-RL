#!/usr/bin/env python3
"""Create or verify the sealed phase-2 P5 test set, without loading a learner."""
import argparse
import csv
import hashlib
import io
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("maps/phase2")
STRATA = tuple((f, b) for f in ("maze", "rooms", "open") for b in ("yes", "no"))
N_STARTS = 200
SUMMARY = ("n", "prot_tuples", "Tp5_prot_forced_n", "Tp5_prot_le90_n",
           "Tp5_prot_meanT", "Tp5_prot_maxT", "Tp5_all_forced", "Tp5_all_maxT")


def require(truth, reason):
    if not truth:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(name):
    return (BASE / "test" / f"{name}.txt", BASE / "starts" / f"{name}_test.txt",
            Path("configs") / f"p5_{name}.txt", BASE / "oracle" / f"{name}.csv")


def list_text(names):
    return "# Phase 2 frozen test split. Each row gives map, starts and opponent.\n" + "".join(
        f"{paths(name)[0]} {paths(name)[1]} P5\n" for name in names)


def kv(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines()
                if line and not line.startswith("#"))


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def candidates(i):
    family, border = STRATA[i]
    for seed in range(4001 + 100*i, 4100 + 100*i):
        yield family, border, seed, f"{family}_{'b' if border == 'yes' else 'nb'}_s{seed}"


def decision(row):
    if 1000*int(row["W_forced"]) < 999*int(row["prot_tuples"]) or int(row["W_max"]) > 90:
        return "W_filter"
    if 100*int(row["Tp5_prot_le90_n"]) < 99*int(row["prot_tuples"]):
        return "T_p5_filter"
    if row["Tp5_prot_forced_n"] != row["prot_tuples"] or int(row["Tp5_prot_maxT"]) > 100:
        return "horizon"
    return "keep"


def stratum(i, binaries, stage):
    # All temporary solver tables are per candidate, then immediately discarded.
    def run(exe, *args):
        subprocess.run([binaries / exe, *args], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)

    log = []
    for family, border, seed, name in candidates(i):
        maze, starts, golden, reference = [stage / file for file in paths(name)]
        subprocess.run([sys.executable, ROOT / "scripts/gen_maps.py", "--family", family,
                        "--border", border, "--seed", str(seed), "--out", maze],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        common = ("--map", maze, "--threads", "1", "--golden-dir", golden.parent)
        run("pm_ptable", *common, "--build")
        gold = kv(golden)
        require(gold["map_sha256"] == digest(maze), f"{name} golden map digest")
        with TemporaryDirectory(dir=stage) as tmp:
            stat = Path(tmp) / "stats.tsv"
            run("pm_oracle", *common, "--stats-out", stat, "--cache", tmp)
            with stat.open() as f:
                stats, = csv.DictReader(f, delimiter="\t")
            require(stats["map"] == name and stats["prot_tuples"] == gold["prot_valid_ordered"]
                    and stats["viol_W_le_Tp5"] == stats["viol_Tp5_le_Tall"] == "0",
                    f"{name} inconsistent exact solver results")
            row = dict(map=name, family=family, border=border, seed=str(seed),
                       W_forced=gold["prot_forced"], W_max=gold["prot_max_T"],
                       **{field: stats[field] for field in SUMMARY})
            row["decision"] = decision(row)
            log.append(row)
            print(name, row["decision"], flush=True)
            if row["decision"] != "keep":
                continue
            args = ("--map", maze, "--out", starts, "--k", "2", "--count", str(N_STARTS),
                    "--stream", f"startset-phase2-test-{name}")
            run("pm_starts", *args)
            run("pm_starts", *args, "--verify")
            run("pm_oracle", *common, "--cache", tmp, "--starts", starts, "--starts-out",
                reference, "--labels", "p5", "--opponents", "P5", "--eval-seed", "0")
        if sum(r["decision"] == "keep" for r in log) == 2:
            return log
    raise RuntimeError(f"Seed range exhausted for {STRATA[i]}")


def layout(path):
    """Use the simulator's 4-neighbor edges and its evader's connected component."""
    lines = path.read_text().splitlines()[:20]
    require(len(lines) == 20 and all(len(line) == 29 for line in lines), f"Grid format {path}")
    walls = "123g" if set("23g") <= set("".join(lines)) else "1"
    free = {(r, c) for r, line in enumerate(lines) for c, ch in enumerate(line) if ch not in walls}
    pac, = ((r, line.index("p")) for r, line in enumerate(lines) if "p" in line)
    graph = {}
    queue = [pac]
    for r, c in queue:
        if (r, c) in graph:
            continue
        adjacent = {((r+dr) % 20, (c+dc) % 29) for dr, dc in ((0,1), (0,-1), (1,0), (-1,0))} & free
        graph[r, c] = adjacent
        queue.extend(adjacent.difference(graph))
    return graph


def distances(graph, start):
    queue = [start]
    d = {start: 0}
    for cell in queue:
        for neighbor in graph[cell]:
            if neighbor not in d:
                d[neighbor] = d[cell] + 1
                queue.append(neighbor)
    return d


def shape(graph):
    """An isomorphism invariant. Distinct values prove distinct graphs."""
    return tuple(sorted(tuple(sorted(len(graph[v]) for v in neighbors))
                        for neighbors in graph.values()))


def prior_shapes():
    files = []
    for path in (ROOT / "maps").rglob("*.txt"):
        if ROOT / BASE in path.parents or "starts" in path.relative_to(ROOT).parts:
            continue
        grid = path.read_text().splitlines()[:20]
        if len(grid) == 20 and all(len(line) == 29 for line in grid) and "p" in "".join(grid):
            files.append(path)
    require(len(files) >= 168, "Need all original maps for novelty checks")
    return {shape(layout(p)) for p in files}, len(files)


def verify_layout(root, row, seen):
    name = row["map"]
    maze, starts, golden, reference = [root / file for file in paths(name)]
    graph = layout(maze)
    signature = shape(graph)
    require(signature not in seen, f"{name} has a prior graph signature")
    seen.add(signature)
    expected = f"# family F_{row['family']} seed {row['seed']} border {row['border']}"
    require(maze.read_text().splitlines()[20] == expected, f"{name} generator parameters")
    info = kv(golden)
    n = len(graph)
    require(info["map"] == name and info["map_sha256"] == digest(maze)
            and info["n"] == row["n"] == str(n)
            and info["prot_forced"] == row["W_forced"] and info["prot_max_T"] == row["W_max"],
            f"{name} golden metadata mismatch")
    d = {cell: distances(graph, cell) for cell in graph}
    tuples = sum(sum(v >= 8 for v in dist.values())**2 for dist in d.values())
    require(tuples == int(row["prot_tuples"]) == int(info["prot_valid_ordered"]),
            f"{name} Protocol R tuple count")
    lines = starts.read_text().splitlines()
    require(lines[0] == f"# map {name} sha256 {digest(maze)}" and lines[1] == "# k 2"
            and f"startset-phase2-test-{name} " in lines[2]
            and len(lines) == N_STARTS + 3, f"{name} start set header or count")
    positions = set()
    for i, line in enumerate(lines[3:]):
        j, r, c, x, y, a, b = map(int, line.split())
        require(i == j and min(d[r, c][x, y], d[r, c][a, b]) >= 8, f"{name} invalid start {i}")
        positions.add(((r, c), *sorted(((x, y), (a, b)))))
    require(len(positions) == N_STARTS, f"{name} duplicate or exchanged start")
    with reference.open() as f:
        records = list(csv.DictReader(f))
    require(len(records) == N_STARTS, f"{name} incomplete oracle rollouts")
    for i, rec in enumerate(records):
        require(rec["map"] == name and rec["opponent"] == "P5" and rec["labels"] == "p5"
                and int(rec["start_id"]) == i and rec["captured"] == "1" and rec["left_forced"] == "0"
                and 1 <= int(rec["T_episode"]) <= int(rec["T_start"]) <= int(row["Tp5_prot_maxT"]),
                f"{name} oracle verification for start {i}")


def check(root):
    with (root / BASE / "CANDIDATES.csv").open() as f:
        rows = list(csv.DictReader(f))
    remaining = iter(rows)
    kept = []
    for i in range(len(STRATA)):
        eligible = 0
        for family, border, seed, name in candidates(i):
            row = next(remaining)
            require((row["map"], row["family"], row["border"], row["seed"]) ==
                    (name, family, border, str(seed)) and row["decision"] == decision(row),
                    f"Inconsistent candidate order or decision on {name}")
            if row["decision"] == "keep":
                kept.append(row)
                eligible += 1
                if eligible == 2:
                    break
        require(eligible == 2, f"Missing test map in {STRATA[i]}")
    names = [r["map"] for r in kept]
    require(next(remaining, None) is None, "Extraneous candidate records")
    require((root / BASE / "STATS.csv").read_text() == csv_text(kept), "Incorrect accepted rows")
    require((root / BASE / "test_set.txt").read_text() == list_text(names), "Test list mismatch")
    files = [file for name in names for file in paths(name)]
    files += [BASE / k for k in ("CANDIDATES.csv", "STATS.csv", "test_set.txt")]
    require((root / BASE / "SHA256SUMS").read_text() ==
            "".join(f"{digest(root / f)}  {f}\n" for f in files), "Phase 2 checksum mismatch")
    seen, old = prior_shapes()
    for row in kept:
        verify_layout(root, row, seen)
    print(f"Verified {len(kept)} new maps against {old} prior layouts, "
          f"{len(kept)*N_STARTS} valid starts, oracle guarantees and SHA256SUMS.")


def build(binaries, jobs):
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        for file in paths("placeholder"):
            (stage / file).parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            batches = pool.map(lambda i: stratum(i, binaries, stage), range(len(STRATA)))
        rows = [r for batch in batches for r in batch]
        kept = [r for r in rows if r["decision"] == "keep"]
        names = [r["map"] for r in kept]
        files = [file for name in names for file in paths(name)]
        for key, content in [("CANDIDATES.csv", csv_text(rows)), ("STATS.csv", csv_text(kept)),
                             ("test_set.txt", list_text(names))]:
            file = BASE / key
            (stage / file).write_text(content)
            files.append(file)
        manifest = BASE / "SHA256SUMS"
        (stage / manifest).write_text("".join(f"{digest(stage / f)}  {f}\n" for f in files))
        files.append(manifest)
        # Verify before changing any files. Refuse to replace a differing frozen artifact.
        check(stage)
        for f in files:
            require(not (ROOT / f).exists() or digest(stage / f) == digest(ROOT / f),
                    f"{f} differs from deterministic rebuild")
        for f in files:
            if not (ROOT / f).exists():
                (ROOT / f).parent.mkdir(parents=True, exist_ok=True)
                (ROOT / f).write_bytes((stage / f).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify frozen inputs without binaries")
    mode.add_argument("--build", action="store_true", help="regenerate and compare all artifacts")
    parser.add_argument("--bin", type=Path, default=ROOT / "build/imit/src/app")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.build:
        build(args.bin.resolve(), args.jobs)
    check(ROOT)
