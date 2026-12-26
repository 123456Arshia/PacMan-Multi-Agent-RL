import random, math, statistics, json, sys
from collections import deque

MAP = sys.argv[1]  # path to map.txt
with open(MAP) as f:
    lines = f.read().split("\n")[:20]
R, C = len(lines), len(lines[0])
assert R == 20 and all(len(l) == 29 for l in lines), [len(l) for l in lines]
G = lines
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up down left right

def ghost_ok(r, c):
    return 0 <= r < R and 0 <= c < C and G[r][c] != '1'

def pac_ok(r, c):
    return 0 <= r < R and 0 <= c < C and G[r][c] not in '123g'

ghost_cells = [(r, c) for r in range(R) for c in range(C) if ghost_ok(r, c)]
pac_cells = [(r, c) for r in range(R) for c in range(C) if pac_ok(r, c)]
gnbr = {p: [(p[0]+dr, p[1]+dc) for dr, dc in DIRS if ghost_ok(p[0]+dr, p[1]+dc)] for p in ghost_cells}
pnbr = {p: [(p[0]+dr, p[1]+dc) for dr, dc in DIRS if pac_ok(p[0]+dr, p[1]+dc)] for p in pac_cells}

def bfs(src, nbr):
    d = {src: 0}; q = deque([src])
    while q:
        u = q.popleft()
        for v in nbr[u]:
            if v not in d:
                d[v] = d[u] + 1; q.append(v)
    return d

# all-pairs ghost-graph distances
GD = {p: bfs(p, gnbr) for p in ghost_cells}

def graph_facts(cells, nbr):
    V = len(cells); E = sum(len(nbr[p]) for p in cells) // 2
    comps = 0; seen = set()
    for p in cells:
        if p not in seen:
            comps += 1; seen |= set(bfs(p, nbr))
    diam = 0
    for p in cells:
        diam = max(diam, max(bfs(p, nbr).values()))
    deg = {}
    for p in cells:
        deg[len(nbr[p])] = deg.get(len(nbr[p]), 0) + 1
    return dict(V=V, E=E, components=comps, cycle_rank=E - V + comps, diameter=diam, degree_hist=deg)

PSTART = [(r, c) for r in range(R) for c in range(C) if G[r][c] == 'p'][0]
GSTARTS = [(r, c) for r in range(R) for c in range(C) if G[r][c] == 'g']

def wilson(x, n, z=1.96):
    p = x / n
    den = 1 + z*z/n
    centre = (p + z*z/(2*n)) / den
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return centre - half, centre + half

H = 500

def episode(seed, k, gpol, ppol, start):
    rng = random.Random(seed)
    ghosts = list(GSTARTS[:k])
    if start == 'fixed':
        pac = PSTART
    else:
        cands = [p for p in pac_cells if all(GD[g][p] >= 8 for g in ghosts)]
        pac = cands[rng.randrange(len(cands))]
    for t in range(1, H + 1):
        # Pac-Man choice (from current state)
        opts = pnbr[pac] + [pac]
        if ppol == 'stationary':
            pn = pac
        elif ppol == 'random':
            pn = opts[rng.randrange(len(opts))]
        else:  # flee
            sc = [min(GD[g][o] for g in ghosts) for o in opts]
            m = max(sc); best = [o for o, s in zip(opts, sc) if s == m]
            pn = best[rng.randrange(len(best))]
        # ghost choices (from current state)
        newg = []
        for g in ghosts:
            nb = gnbr[g]
            if gpol == 'greedy':
                dg = GD[pac][g]
                best = [v for v in nb if GD[pac][v] == dg - 1]
                newg.append(best[rng.randrange(len(best))])
            else:
                newg.append(nb[rng.randrange(len(nb))])
        cap = any(ng == pn for ng in newg) or any(og == pn and ng == pac for og, ng in zip(ghosts, newg))
        pac, ghosts = pn, newg
        if cap:
            return t
    return None

def run(k, gpol, ppol, start, n=200):
    steps = [episode(s, k, gpol, ppol, start) for s in range(n)]
    capd = [s for s in steps if s is not None]
    x = len(capd); lo, hi = wilson(x, n)
    return dict(ghosts=gpol, k=k, pacman=ppol, start=start, capture_rate=x/n, ci_low=lo, ci_high=hi,
                timeouts=n - x,
                median_capture_step=statistics.median(capd) if capd else None,
                mean_capture_step=statistics.mean(capd) if capd else None)

if __name__ == '__main__':
    facts = dict(rows=R, cols=C, nonwall_cells=len(ghost_cells),
                 pac_graph=graph_facts(pac_cells, pnbr), ghost_graph=graph_facts(ghost_cells, gnbr),
                 pac_start=PSTART, ghost_starts=GSTARTS,
                 random_start_candidates={k: len([p for p in pac_cells if all(GD[g][p] >= 8 for g in GSTARTS[:k])]) for k in range(1, 5)},
                 pstart_dist_to_ghosts=[GD[g][PSTART] for g in GSTARTS])
    print(json.dumps(facts, default=str))
    cfgs = [(k, 'greedy', pp, st) for k in (1, 2, 3, 4) for pp in ('stationary', 'random', 'flee') for st in ('fixed', 'random')]
    cfgs += [(4, 'random', pp, st) for pp in ('random', 'flee') for st in ('fixed', 'random')]
    res = [run(*c) for c in cfgs]
    for r in res:
        print(json.dumps(r))
    with open(sys.argv[2], 'w') as f:
        json.dump(dict(facts=facts, results=res), f, indent=1, default=str)
