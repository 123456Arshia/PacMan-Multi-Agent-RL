"""Check a repeated simulation from the saved flow weights on one map and seed.

Run after building the Cython engine. Only the temporary directory is written.
The CSV on stdout compares each replay with the archived Colab episodes.
"""
import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from pursuit import phase2 as p, evaluate
from flow_study import run
from phase2_replay import load


def replay(root, index, seed, times):
    p.init_worker()
    maze, starts = p.test_layouts(False)[index]
    expected = load(root/'test_episodes.csv', maze, seed)
    predictions = load(root/'forecasts.csv', maze, seed)
    if len(expected) != 400 or predictions.keys() != expected.keys():
        raise ValueError("Missing archived episodes or forecasts")
    with TemporaryDirectory() as d:
        temp = Path(d)
        for name in ('models','train','run.json'):
            (temp/name).symlink_to((root/name).resolve())
        (temp/'eval').mkdir()
        p.data.CACHE = evaluate.CACHE = temp/'tables'
        first = None
        for i in range(times):
            tag = f"{p.digest(root/'frozen.json')}-{i}"
            run.evaluate_map((temp, maze, starts, (seed,), False, tag))
            current = load(temp/'eval'/f'{maze.stem}.csv', maze, seed)
            forecasts = load(temp/'eval'/f'{maze.stem}.forecasts.csv', maze, seed)
            if current.keys() != expected.keys() or forecasts.keys() != expected.keys():
                raise ValueError("Missing local row")
            if first is not None and first != (current, forecasts):
                raise ValueError("Repeated local runs disagree")
            first = current, forecasts
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["map","seed","policy","repetitions","episodes","changed_rows","changed_captures",
                  "colab_captures","local_captures","changed_capture_start_ids","max_particle_difference"])
    for name in run.POLICIES:
        keys = [k for k in expected if k[0] == name]
        changes = [k[1] for k in keys if expected[k]['captured'] != current[k]['captured']]
        gap = max(abs(float(predictions[k][f'z{i}']) - float(forecasts[k][f'z{i}']))
                  for k in keys for i in range(16))
        out.writerow([maze.stem, seed, name, times, len(keys), sum(expected[k]!=current[k] for k in keys),
                      len(changes), sum(int(expected[k]['captured']) for k in keys),
                      sum(int(current[k]['captured']) for k in keys), " ".join(map(str,changes)),
                      f"{gap:.9g}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=p.ROOT/"results/flow")
    parser.add_argument("--seed", type=int, choices=p.SEEDS, default=0)
    parser.add_argument("--map-index", type=int, choices=range(12), default=0)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    replay(args.dir, args.map_index, args.seed, args.repeat)
