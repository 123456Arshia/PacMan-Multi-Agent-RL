"""Generate and validate fixed examples with the repository's existing oracle."""
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/graph_policy"
CACHE = RUN / "tables"
DATA = RUN / "data"
N = 2000
RECORD = np.dtype([
    ("pos", "<u2", 3), ("T", "<u2"), ("optimal", "<u2"), ("legal", "<u2"),
    ("kind", "u1"), ("heldout", "u1"), ("t", "u1"), ("pad", "u1"), ("regret", "u1", 16)
])


def layouts(split):
    name, count = {"train": ("imit_train_set.txt", 24), "val": ("val_set.txt", 6),
                   "test": ("test_set.txt", 15)}[split]
    if split == "test":
        with (ROOT / "results/imit/oracle_stats.csv").open() as stream:
            allowed = {r["map"] for r in csv.DictReader(stream) if r["split"] == "test"
                       and 100 * int(r["Tp5_prot_le90_n"]) >= 99 * int(r["prot_tuples"])}
        if len(allowed) != count:
            raise ValueError("Unexpected eligibility count")
    files = []
    for line in (ROOT / "maps/e3" / name).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        maze, starts, opp = line.split()
        if split == "test" and Path(maze).stem not in allowed:
            continue
        if opp != "P5" or (split != "test" and Path(maze).parent != Path("maps/e3") / split):
            raise ValueError(f"Wrong split or opponent in {name}")
        files.append((ROOT / maze, ROOT / starts))
    if len({m.stem for m, _ in files}) != count or len(files) != count:
        raise ValueError(f"Expected {count} layouts in {name}")
    return files


def dataset_path(maze, starts):
    # Don't reuse labels if the frozen starts or the map changed.
    digest = hashlib.sha256(maze.read_bytes() + starts.read_bytes()).hexdigest()
    return DATA / f"{maze.stem}-{N}-{digest[:16]}.imitds"


def read_samples(maze, starts, split, path=None):
    with (path or dataset_path(maze, starts)).open("rb") as f:
        if f.readline() != b"pm-imitds-v2\n":
            raise ValueError("Unexpected oracle file version")
        header = {}
        for line in f:
            if line == b"end\n":
                break
            key, val = line.decode().strip().split(" ", 1)
            header[key] = val
        else:
            raise ValueError("Incomplete oracle header")
        records = np.frombuffer(f.read(), dtype=RECORD)
    expected = dict(map=maze.stem, map_sha256=hashlib.sha256(maze.read_bytes()).hexdigest(),
                    samples=str(2*N), seed="0", labels="p5", H="100", traj_evaders="P5",
                    solver="simgame-v1")
    if not expected.items() <= header.items() or len(records) != 2*N:
        raise ValueError(f"Incompatible oracle file for {maze.stem}")
    if not np.array_equal(np.bincount(records["kind"]), [N, N]):
        raise ValueError("Unbalanced state kinds")
    reg = records["regret"]
    bits = 1 << np.arange(16)
    if not (np.all(records["optimal"]) and np.all((reg == 0) @ bits == records["optimal"])
            and np.all((reg != 255) @ bits == records["legal"])):
        raise ValueError("Invalid oracle masks or regrets")
    if np.any(records["heldout"] > 2):
        raise ValueError("Invalid holdout flag")
    if split == "train" and np.any(records["heldout"] == 0):
        uniform = records["heldout"][records["kind"] == 1]
        if (not np.array_equal(uniform != 0, np.arange(N) % 10 == 0)
                or int(header["traj_heldout_starts"]) != (int(header["traj_starts"]) + 9) // 10):
            raise ValueError("Unexpected training holdout schedule")
        return records[records["heldout"] == 0]
    if split in ("val", "test") and np.all(records["heldout"]):
        return records
    raise ValueError(f"Wrong holdout flags for {split}")


def generate(item):
    split, maze, starts = item
    path = dataset_path(maze, starts)
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        subprocess.run([ROOT / "build/imit/src/app/pm_oracle", "--map", maze, "--threads", "1",
                        "--cache", CACHE, "--labels", "p5", "--dataset-out", tmp,
                        "--traj-states", str(N), "--unif-states", str(N), "--seed", "0",
                        "--holdout-every", "10" if split == "train" else "1",
                        "--evaders", "P5", "--exclude", starts], check=True, cwd=ROOT)
        read_samples(maze, starts, split, tmp)
        tmp.replace(path)
    print(maze.stem, split, len(read_samples(maze, starts, split)), flush=True)


def prepare(splits):
    DATA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    tasks = [(s, m, f) for s in splits for m, f in layouts(s)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(generate, tasks))


if __name__ == "__main__":
    prepare(("train", "val"))
