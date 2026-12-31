"""Reproduce the one-game analysis and the paired table from the code/ directory.

Run the ordinary Python engine build in the paper first. Invoke with Python 3.11.
Uses CPU inference, no learning, no changes to the stored games or weights.
"""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / d) for d in ('scripts', 'build/python', 'python')]
import _engine
import controls_report as report
from controls_study.learner import network
from pursuit import phase2
from pursuit.policy import Graph
from pursuit.rl_train import potential


def compare(study, split):
    roster = study.maps[split]
    arrays = []
    for policy in ('teacher/greedy/0', 'controls/hybrid_n5/192'):
        rows = study.steps[split + (policy,)]
        arrays.append(np.array([[c[0] for c in group] for group in rows], dtype=bool))
    teacher, hybrid = arrays
    assert teacher.shape == hybrid.shape == (36, 10, 100)
    for family, expected in (
        ('maze', (4623, 3005, 1368, 3004)),
        ('rooms', (6793, 1067, 1262, 2878)),
        ('open', (4857, 1682, 2049, 3412)),
        ('all', (16273, 5754, 4679, 9294)),
    ):
        indices = [i for i, m in enumerate(roster) if family == 'all' or family in m]
        counts = tuple(int(a[indices].sum()) for a in
                       (teacher & hybrid, hybrid & ~teacher, teacher & ~hybrid, ~teacher & ~hybrid))
        print(f'{family}: both, hybrid only, teacher only, neither = {counts}')
        assert counts == expected


@torch.inference_mode()
def inspect(study, split, cache):
    record = json.loads((ROOT / 'demo/pursuit.json').read_text())
    maze = record['map']
    start = record['start_id']
    grid = ROOT / f'maps/controls/test/{maze}.txt'
    starts = ROOT / f'maps/controls/starts/{maze}_test.txt'
    cells = [(r, c) for r, line in enumerate(grid.read_text().splitlines()[:20])
             for c, val in enumerate(line) if val != '1']
    subprocess.run([ROOT / 'build/imit/src/app/pm_oracle', '--map', grid,
                    '--golden-dir', ROOT / 'configs', '--cache', cache,
                    '--stats-out', cache / 'stats.tsv'], check=True)
    judge = _engine.Layout(grid)
    graph = Graph(*judge.graph())
    rows = judge.reset(starts)
    while len(rows):
        rows, _, _ = judge.step(None)
    teacher = phase2.read_model(ROOT / 'results/phase2', 0, 'gnn_il').eval()
    hybrid = network('hybrid_n5')
    weights = torch.load(ROOT / 'results/controls/models/seed0.pt',
                         weights_only=True, map_location='cpu')
    hybrid.load_state_dict(weights['states']['hybrid_n5'][192])
    hybrid.eval()

    for key, net, expected in (('solver', None, (True, 55, 55)),
                               ('teacher', teacher, (False, 100, 79)),
                               ('hybrid', hybrid, (True, 67, 56))):
        game = _engine.Layout(grid)
        active = game.reset(starts)
        positions, moves, scores = [], [], []
        won = False
        while len(active):
            # Each start has its own random stream. Other starts take their first legal pair.
            states = active[:, 1:]
            x, mask = graph.encode(states)
            actions = mask.argmax(1).astype(np.int32)
            i = np.flatnonzero(active[:, 0] == start)
            if len(i):
                row = i.item()
                positions.append(states[row].copy())
                if net is None:
                    optimal = int(judge.audit(cache, states[row:row+1])[0, 1])
                    choice = (optimal & -optimal).bit_length() - 1
                else:
                    value = net(torch.from_numpy(x[row:row+1])).squeeze().numpy()
                    value[~mask[row]] = -np.inf
                    choice = int(value.argmax())
                    scores.append(value)
                actions[row] = choice
                moves.append(choice)
            active, wins, losses = game.step(actions)
            if start in wins or start in losses:
                won = start in wins
                break
        pos = np.array(positions, dtype=np.int32)
        times, masks = judge.audit(cache, pos).T
        hits = sum(bool(int(m) & (1 << a)) for m, a in zip(masks, moves))
        coords = [[list(cells[u]) for u in row] for row in pos]
        print(f'{key}: win, moves, optimal moves = {won}, {len(moves)}, {hits}')
        assert (won, len(moves), hits) == expected
        if key in record:
            assert coords == record[key]['positions'][:-1]
        if net is not None:
            print('opening scores by legal index:', {int(j): round(float(scores[0][j]), 6)
                    for j in np.flatnonzero(np.isfinite(scores[0]))})
            name = 'teacher/greedy/0' if key == 'teacher' else 'controls/hybrid_n5/192'
            m = study.maps[split].index(maze)
            archived = study.steps[split + (name,)][m][0]
            assert (won, len(moves)) == (archived[0][start], archived[1][start])
        if key == 'teacher':
            first = np.flatnonzero(times > 100 - np.arange(len(moves)))[0]
            assert first == 86
            print('First lost deadline guarantee after move', first)
        if key == 'solver':
            print('Potential immediately before capture', potential(graph, pos[-1:])[0])
            last = torch.from_numpy(graph.encode(pos[-1:])[0])
            assert all(phase2.read_model(ROOT / 'results/phase2', seed, 'gnn_il').eval()
                       (last).squeeze().masked_fill(last[0, :, 0] == 0, -torch.inf)
                       .argmax().item() == 9 for seed in range(10))
        for i in {'teacher': (0, 85, 86), 'solver': (0, 54), 'hybrid': (0, 63, 66)}[key]:
            print(f'Before move {i+1}: {coords[i]}, T={times[i]}, h={100-i}, '
                  f'action={moves[i]}, optimal={[j for j in range(16) if masks[i] & (1 << j)]}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    data = report.Study()
    key = ('controls', 'controls', 'P5')
    compare(data, key)
    with tempfile.TemporaryDirectory() as folder:
        inspect(data, key, Path(folder))
