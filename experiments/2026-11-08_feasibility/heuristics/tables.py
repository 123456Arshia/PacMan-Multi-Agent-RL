# Builds markdown tables from results.csv, g1g2.csv, ropt1.csv, ropt2.csv  (python3 -I tables.py <dir>)
import csv, sys, os, collections
D = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(D, 'results.csv'))))
maps = ['arena_pillars', 'vendored', 'branch_a', 'loops_a', 'loops_b', 'choke_rooms']
Ps = ['P0', 'P1', 'P2', 'P3', 'P4']; Gs = ['G0', 'G1', 'G2', 'G3', 'G4']
idx = {(r['map'], r['start'], int(r['k']), r['P'], r['G']): r for r in rows}
out = []
w = out.append

def f2(x): return '%.2f' % float(x)

# ---- compact capture-rate grids
for st in ['random', 'default']:
    w(f'\n### Capture rate within H=500, start={st} (500 episodes; cells: k=1/k=2/k=3/k=4)\n')
    for m in maps:
        w(f'\n**{m}**\n')
        w('| Pac \\ ghosts | ' + ' | '.join(Gs) + ' |'); w('|---' * 6 + '|')
        for P in Ps:
            cells = []
            for G in Gs:
                cells.append(' / '.join(f2(idx[(m, st, k, P, G)]['rate']) for k in range(1, 5)))
            w(f'| {P} | ' + ' | '.join(cells) + ' |')

# ---- best heuristic per (map, P, k)
w('\n### Best ghost heuristic per (map, Pac-Man policy, k), random starts: capture rate H=500 [Wilson 95% CI] (rate H=200), heuristic\n')
w('| map | P | k=1 | k=2 | k=3 | k=4 |'); w('|---|---|---|---|---|---|')
best = {}
for m in maps:
    for P in Ps:
        cells = []
        for k in range(1, 5):
            cand = [idx[(m, 'random', k, P, G)] for G in Gs]
            b = max(cand, key=lambda r: (float(r['rate']), float(r['rate200']), -float(r['rmst500'])))
            best[(m, P, k)] = b
            cells.append(f"{f2(b['rate'])} [{f2(b['wilson_lo'])},{f2(b['wilson_hi'])}] ({f2(b['rate200'])}) {b['G']}")
        w(f'| {m} | {P} | ' + ' | '.join(cells) + ' |')

# ---- saturation summary for learner-relevant opponents P1-P4
w('\n### Saturation: number of (P in P1..P4) where the best heuristic reaches >=0.95 capture (H=500 / H=200), random starts\n')
w('| map | k=1 | k=2 | k=3 | k=4 |'); w('|---|---|---|---|---|')
for m in maps:
    cells = []
    for k in range(1, 5):
        a = sum(float(best[(m, P, k)]['rate']) >= 0.95 for P in Ps[1:]); b = sum(float(best[(m, P, k)]['rate200']) >= 0.95 for P in Ps[1:])
        cells.append(f'{a}/4 , {b}/4')
    w(f'| {m} | ' + ' | '.join(cells) + ' |')

# ---- cost table
w('\n### Per-step decision cost (microseconds, mean over all steps; pooled over maps, P, starts) -- includes ~0.024 us timer overhead\n')
w('| ghosts | k=1 | k=2 | k=3 | k=4 |'); w('|---|---|---|---|---|')
for G in Gs:
    cells = []
    for k in range(1, 5):
        s = sum(int(r['steps']) for r in rows if r['G'] == G and int(r['k']) == k)
        t = sum(float(r['ghost_us']) * int(r['steps']) for r in rows if r['G'] == G and int(r['k']) == k)
        mx = max(float(r['ghost_us']) for r in rows if r['G'] == G and int(r['k']) == k)
        cells.append(f'{t / s:.3f} (max cfg {mx:.3f})')
    w(f'| {G} | ' + ' | '.join(cells) + ' |')
w('\n| Pac-Man | k=1 | k=2 | k=3 | k=4 |'); w('|---|---|---|---|---|')
for P in Ps:
    cells = []
    for k in range(1, 5):
        s = sum(int(r['steps']) for r in rows if r['P'] == P and int(r['k']) == k)
        t = sum(float(r['pac_us']) * int(r['steps']) for r in rows if r['P'] == P and int(r['k']) == k)
        cells.append(f'{t / s:.3f}')
    w(f'| {P} | ' + ' | '.join(cells) + ' |')

# ---- G3 per map cost at k=4
w('\n### G3 ghost-team cost per step by map (us), k=3 / k=4 (pooled over P, starts)\n')
w('| map | n cells | k=3 | k=4 |'); w('|---|---|---|---|')
ncells = {'arena_pillars': 462, 'vendored': 286, 'branch_a': 206, 'loops_a': 144, 'loops_b': 151, 'choke_rooms': 353}
for m in maps:
    cells = []
    for k in (3, 4):
        rr = [r for r in rows if r['map'] == m and r['G'] == 'G3' and int(r['k']) == k]
        s = sum(int(r['steps']) for r in rr); t = sum(float(r['ghost_us']) * int(r['steps']) for r in rr)
        cells.append(f'{t / s:.2f}')
    w(f'| {m} | {ncells[m]} | ' + ' | '.join(cells) + ' |')

# ---- G1 vs G2
g = list(csv.DictReader(open(os.path.join(D, 'g1g2.csv'))))
w('\n### G1 vs G2 decision difference, k=2 (evaluated on every state visited in k=2 runs; pooled over P0-P4)\n')
w('Columns: frac_disjoint = fraction of steps where, for at least one ghost, the G1 argmin set and the G2 argmin set share no move (decisions necessarily differ); '
  'not_identical = fraction of steps where the sets differ for at least one ghost; exp_differ = expected fraction of steps where the joint chosen move differs if each heuristic breaks ties independently uniformly.\n')
w('| map | start | states from | steps | frac_disjoint | not_identical | exp_differ |'); w('|---|---|---|---|---|---|---|')
for m in maps:
    for st in ['random', 'default']:
        for G in ['G1', 'G2']:
            rr = [r for r in g if r['map'] == m and r['start'] == st and r['G'] == G]
            s = sum(int(r['steps']) for r in rr)
            a = sum(float(r['frac_disjoint']) * int(r['steps']) for r in rr) / s
            b = sum(float(r['frac_not_identical']) * int(r['steps']) for r in rr) / s
            c = sum(float(r['expected_frac_differ']) * int(r['steps']) for r in rr) / s
            w(f'| {m} | {st} | {G} runs | {s} | {a:.4f} | {b:.4f} | {c:.4f} |')
w('\nPer Pac-Man policy (random starts, states from G2 runs): frac_disjoint\n')
w('| map | ' + ' | '.join(Ps) + ' |'); w('|---' * 6 + '|')
for m in maps:
    cells = []
    for P in Ps:
        r = [x for x in g if x['map'] == m and x['start'] == 'random' and x['G'] == 'G2' and x['P'] == P][0]
        cells.append(f"{float(r['frac_disjoint']):.4f}")
    w(f'| {m} | ' + ' | '.join(cells) + ' |')

# ---- R-opt
if os.path.exists(os.path.join(D, 'ropt1.csv')):
    w('\n### R-opt(P), k=1 (exact value iteration; ghost knows P). Capture probability within H\n')
    w('| map | P | mean over the 500 R starts H=500 (H=200) | default start H=500 (H=200) | mean over ALL valid R starts H=500 | frac of valid starts with V>=0.999 | min V over valid starts |'); w('|---|---|---|---|---|---|---|')
    for r in csv.DictReader(open(os.path.join(D, 'ropt1.csv'))):
        w(f"| {r['map']} | {r['P']} | {r['mean_V500_random500']} ({r['mean_V200_random500']}) | {r['V500_default']} ({r['V200_default']}) | {r['mean_V500_allstarts']} | {r['frac_allstarts_V500_ge_0.999']} | {r['min_V500_allstarts']} |")
if os.path.exists(os.path.join(D, 'ropt2.csv')):
    w('\n### R-opt(P), k=2 (exact value iteration; ghosts know P). Capture probability within H\n')
    w('| map | P | mean over the 500 R starts H=500 (H=200) | default start H=500 (H=200) | best heuristic, random, H=500 (H=200) |'); w('|---|---|---|---|---|')
    for r in csv.DictReader(open(os.path.join(D, 'ropt2.csv'))):
        b = best[(r['map'], r['P'], 2)]
        w(f"| {r['map']} | {r['P']} | {r['mean_V500_random500']} ({r['mean_V200_random500']}) | {r['V500_default']} ({r['V200_default']}) | {f2(b['rate'])} ({f2(b['rate200'])}) {b['G']} |")

if os.path.exists(os.path.join(D, 'rgame.csv')):
    w('\n### R-game: forced capture vs adversarial Pac-Man (exact attractor computation; all valid R starts = ordered ghost tuples with every ghost at BFS >= 8)\n')
    w('order a = ghosts commit first and Pac-Man sees their move; order b = Pac-Man commits first. T = minimal number of joint steps in which capture can be forced (worst case over Pac-Man).\n')
    w('| map | k | order | valid starts | frac forced (any T) | frac forced T<=500 | frac forced T<=200 | mean forced T | max forced T | default start forced T (0 = not forced) |'); w('|---|---|---|---|---|---|---|---|---|---|')
    for r in csv.DictReader(open(os.path.join(D, 'rgame.csv'))):
        w(f"| {r['map']} | {r['k']} | {r['order']} | {r['valid_starts']} | {float(r['frac_forced']):.4f} | {float(r['frac_forced_le500']):.4f} | {float(r['frac_forced_le200']):.4f} | {r['mean_forced_T']} | {r['max_forced_T']} | {r['default_forced_T']} |")

# ---- full table
full = ['| map | start | k | P | G | rate [Wilson95] | rate H=200 | median T | mean T (caps) | RMST500 | timeouts | share | pac us | ghost us |', '|---' * 14 + '|']
for m in maps:
    for st in ['random', 'default']:
        for k in range(1, 5):
            for P in Ps:
                for G in Gs:
                    r = idx[(m, st, k, P, G)]
                    med = '-' if float(r['median_T']) < 0 else r['median_T']
                    mc = '-' if float(r['mean_T_cap']) < 0 else r['mean_T_cap']
                    full.append(f"| {m} | {st} | {k} | {P} | {G} | {f2(r['rate'])} [{f2(r['wilson_lo'])},{f2(r['wilson_hi'])}] | {f2(r['rate200'])} | {med} | {mc} | {r['rmst500']} | {r['timeouts']} | {r['share_frac']} | {r['pac_us']} | {r['ghost_us']} |")
open(os.path.join(D, 'tables_summary.md'), 'w').write('\n'.join(out) + '\n')
open(os.path.join(D, 'tables_full.md'), 'w').write('\n'.join(full) + '\n')
print('\n'.join(out))
