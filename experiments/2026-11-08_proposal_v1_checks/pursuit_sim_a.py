"""Python exploratory prototype (NOT the C++ simulator) of a Pac-Man pursuit
benchmark on the qt-pac-man maze. Task 1: maze facts. Task 2: pursuit sim.
Usage: python3 -I pursuit_sim.py <map.txt>
"""
import sys, random, math, statistics, json
from collections import deque, Counter

MAP = sys.argv[1]
with open(MAP) as f:
    lines = f.read().split('\n')
grid = [l for l in lines[:20]]
R = len(grid); C = len(grid[0])
assert all(len(r) == C for r in grid), [len(r) for r in grid]

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

def ch(r, c): return grid[r][c]
def ghost_ok(r, c): return 0 <= r < R and 0 <= c < C and ch(r, c) != '1'
def pac_ok(r, c): return ghost_ok(r, c) and ch(r, c) not in '23g'

cells_g = [(r, c) for r in range(R) for c in range(C) if ghost_ok(r, c)]
cells_p = [(r, c) for r in range(R) for c in range(C) if pac_ok(r, c)]

def nbrs(cell, ok):
    r, c = cell
    return [(r + dr, c + dc) for dr, dc in DIRS if ok(r + dr, c + dc)]

NG = {x: nbrs(x, ghost_ok) for x in cells_g}
NP = {x: nbrs(x, pac_ok) for x in cells_p}

def bfs(src, adj):
    d = {src: 0}; q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in d:
                d[v] = d[u] + 1; q.append(v)
    return d

DG = {x: bfs(x, NG) for x in cells_g}  # all-pairs, ghost graph
DP = {x: bfs(x, NP) for x in cells_p}  # all-pairs, Pac-Man graph

ghost_starts = [(r, c) for r in range(R) for c in range(C) if ch(r, c) == 'g']
pstart = [(r, c) for r in range(R) for c in range(C) if ch(r, c) == 'p'][0]

def components(cells, adj):
    seen = set(); comps = []
    for s in cells:
        if s in seen: continue
        d = bfs(s, adj); seen |= set(d); comps.append(len(d))
    return comps

def maze_facts():
    cnt = Counter(ch for row in grid for ch in row)
    Ep = sum(len(v) for v in NP.values()) // 2
    Eg = sum(len(v) for v in NG.values()) // 2
    compsP = components(cells_p, NP); compsG = components(cells_g, NG)
    deg = Counter(len(NP[x]) for x in cells_p)
    ds = [DP[a][b] for i, a in enumerate(cells_p) for b in cells_p[i + 1:]]
    border_open = [(r, c) for r in range(R) for c in range(C)
                   if (r in (0, R - 1) or c in (0, C - 1)) and ch(r, c) != '1']
    gdeg = Counter(len(NG[x]) for x in cells_g)
    return {
        'dims_rows_cols': [R, C],
        'char_counts': dict(sorted(cnt.items())),
        'pacman_free_cells': len(cells_p),
        'ghost_free_cells': len(cells_g),
        'pacman_edges': Ep, 'ghost_edges': Eg,
        'pacman_components': compsP, 'ghost_components': compsG,
        'pacman_cycle_rank_E_minus_V_plus_1': Ep - len(cells_p) + len(compsP),
        'ghost_cycle_rank': Eg - len(cells_g) + len(compsG),
        'pacman_degree_hist': dict(sorted(deg.items())),
        'ghost_degree_hist': dict(sorted(gdeg.items())),
        'pacman_diameter': max(ds), 'pacman_mean_pairwise_dist': sum(ds) / len(ds),
        'border_open_cells(wrap tunnel candidates)': border_open,
        'ghost_starts': ghost_starts, 'pacman_start': pstart,
        'ghost_graph_dist_g_to_p': [DG[g][pstart] for g in ghost_starts],
        'gate_cell': [(r, c) for r in range(R) for c in range(C) if ch(r, c) == '2'],
        'pacman_dead_ends': [x for x in cells_p if len(NP[x]) == 1],
    }

# ---------------- simulation ----------------
H = 500

def wilson(x, n, z=1.959963984540054):
    p = x / n; den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half

def run_episode(seed, k, gpol, ppol, smode):
    rng = random.Random(seed)
    ghosts = ghost_starts[:k]
    if smode == 'fixed':
        pac = pstart
    else:
        cand = [x for x in cells_p if all(DG[g][x] >= 8 for g in ghosts)]
        pac = rng.choice(cand)
    for t in range(1, H + 1):
        # Pac-Man chooses from current state
        opts = NP[pac] + [pac]  # moves + STAY (STAY last)
        if ppol == 'stationary':
            pnew = pac
        elif ppol == 'random':
            pnew = rng.choice(opts)
        else:  # flee
            sc = [min(DG[o][g] for g in ghosts) for o in opts]
            m = max(sc)
            pnew = rng.choice([o for o, s in zip(opts, sc) if s == m])
        # ghosts choose from same state (Pac-Man's CURRENT cell)
        gnew = []
        for g in ghosts:
            if gpol == 'greedy':
                d = DG[pac][g]
                best = [n for n in NG[g] if DG[pac][n] == d - 1]
                gnew.append(rng.choice(best))
            else:
                gnew.append(rng.choice(NG[g]))
        cap = any(gn == pnew for gn in gnew) or any(
            gn == pac and go == pnew for go, gn in zip(ghosts, gnew))
        ghosts, pac = gnew, pnew
        if cap:
            return t
    return None

def main():
    facts = maze_facts()
    print(json.dumps(facts, indent=1, default=str))
    configs = []
    for k in (1, 2, 3, 4):
        for pp in ('stationary', 'random', 'flee'):
            for sm in ('fixed', 'random'):
                configs.append(('greedy', k, pp, sm))
    for pp in ('random', 'flee'):
        for sm in ('fixed', 'random'):
            configs.append(('random', 4, pp, sm))
    results = []
    print('\nghosts k pacman start | rate [wilson95] timeouts median mean')
    for gp, k, pp, sm in configs:
        steps = [run_episode(s, k, gp, pp, sm) for s in range(200)]
        capt = [x for x in steps if x is not None]
        lo, hi = wilson(len(capt), 200)
        res = dict(ghosts=gp, k=k, pacman=pp, start=sm, capture_rate=len(capt) / 200,
                   ci_low=round(lo, 4), ci_high=round(hi, 4), timeouts=200 - len(capt),
                   median_capture_step=statistics.median(capt) if capt else None,
                   mean_capture_step=round(statistics.mean(capt), 2) if capt else None,
                   min_step=min(capt) if capt else None, max_step=max(capt) if capt else None)
        results.append(res)
        print(gp, k, pp, sm, '|', res['capture_rate'], [res['ci_low'], res['ci_high']],
              res['timeouts'], res['median_capture_step'], res['mean_capture_step'],
              res['min_step'], res['max_step'])
    with open(sys.argv[2], 'w') as f:
        json.dump({'facts': facts, 'results': results}, f, indent=1, default=str)

main()
