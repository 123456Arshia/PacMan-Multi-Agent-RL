"""Replay one entire seed and map from saved CPU weights, leaving the study unchanged.

Requires the Python simulator build and PYTHONPATH from python/README.md.
"""
import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pursuit import phase2 as p
from pursuit import evaluate


def load(path, maze, seed):
    with path.open() as f:
        return {(row['policy'],int(row['start_id'])): row for row in csv.DictReader(f)
                if int(row['seed']) == seed and row['map'] == maze.stem}


def replay(root, index, seed, times):
    p.init_worker()
    maze, starts = p.test_layouts(False)[index]
    expected = load(root/'test_episodes.csv', maze, seed)
    if len(expected) != 2000:
        raise ValueError("Expected all ten policies and 200 paired starts")
    with TemporaryDirectory() as d:
        temp = Path(d)
        for name in ('models','train','run.json'):
            (temp/name).symlink_to((root/name).resolve())
        (temp/'eval').mkdir()
        p.data.CACHE = evaluate.CACHE = temp/'tables'
        first = None
        for i in range(times):
            # A different local shard tag forces fresh rollouts for each repetition.
            tag = f"{p.digest(root/'frozen.json')}-{i}"
            p.evaluate_map((temp, maze, starts, (seed,), False, tag))
            current = load(temp/'eval'/f'{maze.stem}.csv', maze, seed)
            if current.keys() != expected.keys():
                raise ValueError("Missing local episode")
            if first is not None and first != current:
                raise ValueError("Repeated local runs disagree")
            first = current
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["map","seed","policy","repetitions","episodes","changed_rows","changed_captures",
                  "reference_captures","local_captures","changed_capture_start_ids"])
    for name in p.POLICIES:
        keys = [k for k in expected if k[0] == name]
        changes = [k[1] for k in keys if expected[k]['captured'] != first[k]['captured']]
        out.writerow([maze.stem,seed,name,times,len(keys),sum(expected[k]!=first[k] for k in keys),
                      len(changes),sum(int(expected[k]['captured']) for k in keys),
                      sum(int(first[k]['captured']) for k in keys), " ".join(map(str,changes))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=p.ROOT/"results/phase2")
    parser.add_argument("--seed", type=int, choices=p.SEEDS, default=0)
    parser.add_argument("--map-index", type=int, choices=range(12), default=0)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    replay(args.dir,args.map_index,args.seed,args.repeat)
