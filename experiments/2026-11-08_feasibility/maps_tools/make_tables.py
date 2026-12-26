"""Emit markdown tables from stats.json and out_<map>.txt. Run: python3 -I make_tables.py > tables.md"""
import json, re

ORDER = ['arena_pillars', 'vendored', 'branch_a', 'loops_a', 'loops_b', 'choke_rooms']
S = json.load(open('stats.json'))

print('### Graph statistics\n')
cols = ['free_cells', 'components', 'edges', 'cycle_rank', 'articulation_points', 'bridges', 'hair_cells', 'diameter', 'mean_bfs_distance', 'bipartite']
print('| map | V | comp | E | E-V+1 | deg1 (dead ends) | deg2 | deg3 | deg4 | artic. pts | bridges | hair cells | diameter | mean BFS | bipartite |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for m in ORDER:
    s = S[m]; d = s['degree_hist']
    print(f"| {m} | {s['free_cells']} | {s['components']} | {s['edges']} | {s['cycle_rank']} | {d['1_dead_end']} | {d['2_corridor_or_bend']} | {d['3_T_junction']} | {d['4_cross']} | {s['articulation_points']} | {s['bridges']} | {s['hair_cells']} | {s['diameter']} | {s['mean_bfs_distance']} | {s['bipartite']} |")

print('\n### Starts and distance structure\n')
print('| map | p (row,col) | G (row,col) | BFS p->G | unordered pairs | pairs d>=8 (unordered / ordered) | frac | mean maze/Manhattan | max maze/Manhattan | pairs Manhattan<=4 & maze>=20 |')
print('|---|---|---|---|---|---|---|---|---|---|')
for m in ORDER:
    s = S[m]
    gs = ' '.join(f'({r},{c})' for r, c in s['ghost_starts'])
    print(f"| {m} | ({s['pacman_start'][0]},{s['pacman_start'][1]}) | {gs} | {s['p_to_G_dist']} | {s['unordered_pairs_total']} | {s['unordered_pairs_dist_ge8']} / {s['ordered_pairs_dist_ge8']} | {s['frac_pairs_dist_ge8']} | {s['mean_maze_over_manhattan']} | {s['max_maze_over_manhattan']} | {s['pairs_manhattan_le4_maze_ge20']} |")

print('\n### Exact game solution (worst case, deterministic strategies)\n')
print('| map | 1 ghost: starts | 1 ghost: ghost forces capture | 1 ghost: evader sure-safe | 2 ghosts: starts | 2 ghosts: ghost forces capture | 2 ghosts: evader sure-safe | 2 ghosts: neither | forced capture steps mean / max | 2 ghosts, default p vs any 2 default G: forced steps |')
print('|---|---|---|---|---|---|---|---|---|---|')
for m in ORDER:
    t = open(f'out_{m}.txt').read()
    s1 = re.search(r'SOLVE1 ordered_starts=(\d+) ghost_forced_capture=(\d+) evader_sure_safe=(\d+)', t)
    s2 = re.search(r'SOLVE2 sweeps=\d+ ordered_starts=(\d+) ghost_forced_capture=(\d+) \(([\d.]+)\) evader_sure_safe=(\d+) \(([\d.]+)\) neither=(\d+).*forced_steps mean=([\d.]+) max=(\d+)', t)
    dflt = [int(x) for x in re.findall(r'SOLVE2 default p vs G\d,G\d: forced_capture_steps=(\d+)', t)]
    print(f"| {m} | {s1[1]} | {s1[2]} | {s1[3]} | {s2[1]} | {s2[2]} ({s2[3]}) | {s2[4]} ({s2[5]}) | {s2[6]} | {s2[7]} / {s2[8]} | {min(dflt)}-{max(dflt)} (0 = not forced) |")

print('\n### Scripted baselines (1000 episodes per cell, horizon 500; capture rate, median capture step in brackets)\n')
rows = {}
for m in ORDER:
    for line in open(f'out_{m}.txt'):
        mm = re.match(r'SIM K=(\d) ghosts=(\S+) pac=(\S+) start=(\S+) eps=\d+ capture_rate=([\d.]+) median_steps=(-?\d+) bunching=([\d.]+)', line)
        if mm:
            key = f'K={mm[1]} {mm[2]} vs {mm[3]}'
            rows.setdefault(key, {})[(m, mm[4])] = (mm[5], mm[6], mm[7])
print('| config | ' + ' | '.join(f'{m} default / random' for m in ORDER) + ' |')
print('|---|' + '---|' * len(ORDER))
for key, d in rows.items():
    cells = []
    for m in ORDER:
        a = d[(m, 'default')]; b = d[(m, 'random_d8')]
        f = lambda x: f"{float(x[0]):.3f} [{x[1] if x[1] != '-1' else '-'}]"
        cells.append(f'{f(a)} / {f(b)}')
    print(f'| {key} | ' + ' | '.join(cells) + ' |')
print('\nBunching (fraction of steps with two or more ghosts on one cell), random starts, greedyBFS vs flee:\n')
print('| map | K=2 | K=3 | K=4 |')
print('|---|---|---|---|')
for m in ORDER:
    print(f'| {m} | ' + ' | '.join(rows[f'K={k} greedyBFS vs flee'][(m, "random_d8")][2] for k in (2, 3, 4)) + ' |')

print('\n### Maps (ASCII)\n')
for m in ORDER:
    g = open(f'maps/{m}.txt').read().split('\n')[:20]
    print(f'**{m}**\n\n```\n' + '\n'.join(g) + '\n```\n')
