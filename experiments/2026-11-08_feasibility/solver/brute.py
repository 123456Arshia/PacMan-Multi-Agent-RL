# Independent brute-force reference (pure Python, literal definitions) for tiny maps.
# Usage: python3 -I brute.py MAP DUMPPREFIX
# Compares against the C++ solver dumps (cell ids = reading order of component cells).
import sys, itertools
from collections import deque

path, pref = sys.argv[1], sys.argv[2]
rows = [l.rstrip('\n\r') for l in open(path)][:20]
R, C = len(rows), max(len(r) for r in rows)
def ch(r, c):
    if r < 0 or r >= R or c < 0 or c >= len(rows[r]): return '1'
    return rows[r][c]
free = lambda r, c: ch(r, c) != '1'
pr = [(r, c) for r in range(R) for c in range(C) if ch(r, c) == 'p'][0]
comp = {pr}; q = deque([pr])
while q:
    r, c = q.popleft()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        y = (r + dr, c + dc)
        if free(*y) and y not in comp: comp.add(y); q.append(y)
cells = sorted(comp)
cid = {x: i for i, x in enumerate(cells)}
n = len(cells)
NB = [[cid[(r + dr, c + dc)] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (r + dr, c + dc) in cid] for (r, c) in cells]
OPT = [[i] + NB[i] for i in range(n)]
INF = 10**9
D = [[INF] * n for _ in range(n)]
for s in range(n):
    D[s][s] = 0; q = deque([s])
    while q:
        x = q.popleft()
        for y in NB[x]:
            if D[s][y] == INF: D[s][y] = D[s][x] + 1; q.append(y)

def captured(p, g, pp, gg):
    return any(gg[i] == pp or (gg[i] == p and g[i] == pp) for i in range(len(g)))

def states(k):
    for p in range(n):
        for g in itertools.product(range(n), repeat=k):
            if p not in g: yield (p, g)

def game(k, order):
    T = {}
    level = 0
    while True:
        level += 1
        new = {}
        for (p, g) in states(k):
            if (p, g) in T: continue
            def ok(pp, gg):
                return captured(p, g, pp, gg) or ((pp, gg) in T)
            moves = list(itertools.product(*[NB[x] for x in g]))
            if order == 'a':
                win = any(all(ok(pp, gg) for pp in OPT[p]) for gg in moves)
            else:
                win = all(any(ok(pp, gg) for gg in moves) for pp in OPT[p])
            if win: new[(p, g)] = level
        if not new: return T
        T.update(new)

def policy(pol, p, g):
    opts = OPT[p]
    if pol == 0: return {p: 1.0}
    if pol == 1: return {o: 1.0 / len(opts) for o in opts}
    sc = {}
    for o in opts:
        if pol == 3:
            sc[o] = min(D[o][x] for x in g)
        elif pol == 4:
            worst = INF
            for gg in itertools.product(*[NB[x] for x in g]):
                s = -INF if captured(p, g, o, gg) else min(D[o][x] for x in gg)
                worst = min(worst, s)
            sc[o] = worst
    b = max(sc.values())
    arg = [o for o in opts if sc[o] == b]
    return {o: 1.0 / len(arg) for o in arg}

def mdp(k, pol, Hs):
    V = {s: 0.0 for s in states(k)}
    out = {}
    pis = {s: policy(pol, *s) for s in V}
    for t in range(1, max(Hs) + 1):
        W = {}
        for (p, g) in V:
            pi = pis[(p, g)]
            best = 0.0
            for gg in itertools.product(*[NB[x] for x in g]):
                q = sum(w * (1.0 if captured(p, g, pp, gg) else V[(pp, gg)]) for pp, w in pi.items())
                best = max(best, q)
            W[(p, g)] = best
        V = W
        if t in Hs: out[t] = dict(V)
    return out

def load(fn, k):
    d = {}
    for line in open(fn):
        x = line.split()
        p = int(x[0]); g = tuple(int(v) for v in x[1:1 + k]); d[(p, g)] = float(x[1 + k])
    return d

print(f"map {path}: n={n}")
for k in (1, 2):
    for order in 'ab':
        T = game(k, order)
        cp = load(f"{pref}_game{k}{order}.txt", k)
        mism = sum(1 for s in states(k) if T.get(s, 0) != int(cp[s]))
        nst = sum(1 for _ in states(k))
        forced = len(T); mx = max(T.values()) if T else 0
        print(f"GAME k={k} order={order}: states={nst} forced={forced} maxT={mx}  mismatches_vs_cpp={mism}")
    Hs = [1, 2, 3, 5, 8, 13, 20]
    for pol in (0, 1, 3, 4):
        out = mdp(k, pol, Hs)
        md = 0.0
        for H in Hs:
            cp = load(f"{pref}_mdp{k}_P{pol}_H{H}.txt", k)
            md = max(md, max(abs(out[H][s] - cp[s]) for s in out[H]))
        dflt = None
        print(f"MDP k={k} P{pol}: max|python-cpp| over H in {Hs} = {md:.2e}")
