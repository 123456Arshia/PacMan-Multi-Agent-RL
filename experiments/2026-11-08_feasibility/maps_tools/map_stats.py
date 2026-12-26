"""Validate maps and compute graph statistics. Run: python3 -I map_stats.py <maps_dir> <out.json>
Parsing contract: only the first 20 lines are the grid (vendored.txt has a legend after it).
Free cells: '0', 'p', 'G', '4' (power ball, free in v1). Walls: '1', '2' (gate), '3' (cage), 'g' (cage ghost cells).
For vendored.txt the default ghost starts are the contract cells (7,12),(7,13),(7,15),(7,16)."""
import sys, os, json
from collections import deque

H, W = 20, 29
FREE = set('0pG4')
VENDORED_GHOSTS = [(7, 12), (7, 13), (7, 15), (7, 16)]
D4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def load(path):
    lines = open(path).read().split('\n')
    grid = lines[:H]
    errs = []
    if len(grid) != H or any(len(r) != W for r in grid):
        errs.append('shape')
    for r in range(H):
        for c in range(W):
            if (r in (0, H - 1) or c in (0, W - 1)) and grid[r][c] != '1':
                errs.append(f'border {r},{c}')
    ps = [(r, c) for r in range(H) for c in range(W) if grid[r][c] == 'p']
    Gs = [(r, c) for r in range(H) for c in range(W) if grid[r][c] == 'G']
    if os.path.basename(path) == 'vendored.txt':
        Gs = VENDORED_GHOSTS
    if len(ps) != 1: errs.append(f'p count {len(ps)}')
    if len(Gs) != 4: errs.append(f'G count {len(Gs)}')
    for (r, c) in Gs:
        if grid[r][c] not in FREE: errs.append(f'ghost on wall {r},{c}')
    return grid, ps[0], Gs, errs


def graph(grid):
    cells = [(r, c) for r in range(H) for c in range(W) if grid[r][c] in FREE]
    idx = {v: i for i, v in enumerate(cells)}
    adj = [[idx[(r + dr, c + dc)] for dr, dc in D4 if (r + dr, c + dc) in idx] for (r, c) in cells]
    return cells, idx, adj


def bfs(adj, s):
    d = [-1] * len(adj); d[s] = 0; q = deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if d[v] < 0:
                d[v] = d[u] + 1; q.append(v)
    return d


def articulation(adj):
    n = len(adj); disc = [-1] * n; low = [0] * n; ap = set(); bridges = 0; t = 0
    for root in range(n):
        if disc[root] >= 0: continue
        disc[root] = low[root] = t; t += 1
        stack = [(root, -1, iter(adj[root]))]; rootkids = 0
        while stack:
            u, par, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]: bridges += 1
                    if stack[-1][1] != -1 and low[u] >= disc[p]: ap.add(p)
                continue
            v = nxt
            if disc[v] < 0:
                disc[v] = low[v] = t; t += 1
                if u == root: rootkids += 1
                stack.append((v, u, iter(adj[v])))
            elif v != par:
                low[u] = min(low[u], disc[v])
        if rootkids > 1: ap.add(root)
    return ap, bridges


def two_core_size(adj):
    deg = [len(a) for a in adj]; alive = [True] * len(adj)
    q = deque(i for i, d in enumerate(deg) if d <= 1)
    while q:
        u = q.popleft()
        if not alive[u]: continue
        alive[u] = False
        for v in adj[u]:
            if alive[v]:
                deg[v] -= 1
                if deg[v] == 1: q.append(v)
    return sum(alive)


def stats(path):
    grid, p, Gs, errs = load(path)
    cells, idx, adj = graph(grid)
    n = len(cells)
    E = sum(len(a) for a in adj) // 2
    # components
    seen = [False] * n; comps = 0
    for s in range(n):
        if not seen[s]:
            comps += 1
            for i, x in enumerate(bfs(adj, s)):
                if x >= 0: seen[i] = True
    # bipartite
    col = [-1] * n; bip = True
    for s in range(n):
        if col[s] >= 0: continue
        col[s] = 0; q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if col[v] < 0: col[v] = col[u] ^ 1; q.append(v)
                elif col[v] == col[u]: bip = False
    D = [bfs(adj, s) for s in range(n)]
    diam = 0; tot = 0; npair = 0; far8 = 0; mclose_far = 0; maxratio = 0.0; ratio_sum = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = D[i][j]; diam = max(diam, d); tot += d; npair += 1
            if d >= 8: far8 += 1
            m = abs(cells[i][0] - cells[j][0]) + abs(cells[i][1] - cells[j][1])
            r = d / m; ratio_sum += r; maxratio = max(maxratio, r)
            if m <= 4 and d >= 20: mclose_far += 1
    deg = {k: 0 for k in range(5)}
    for a in adj: deg[len(a)] += 1
    ap, br = articulation(adj)
    pi = idx[p]
    pg = [D[pi][idx[g]] for g in Gs]
    # ghost-ghost spread at default start
    return dict(
        file=os.path.abspath(path), errors=errs, free_cells=n, components=comps, edges=E,
        cycle_rank=E - n + comps, degree_hist={'1_dead_end': deg[1], '2_corridor_or_bend': deg[2], '3_T_junction': deg[3], '4_cross': deg[4], '0_isolated': deg[0]},
        articulation_points=len(ap), bridges=br, two_core_cells=two_core_size(adj), hair_cells=n - two_core_size(adj),
        diameter=diam, mean_bfs_distance=round(tot / npair, 3), bipartite=bip,
        pacman_start=list(p), ghost_starts=[list(g) for g in Gs], p_to_G_dist=pg,
        unordered_pairs_total=npair, unordered_pairs_dist_ge8=far8, ordered_pairs_dist_ge8=2 * far8,
        frac_pairs_dist_ge8=round(far8 / npair, 4),
        mean_maze_over_manhattan=round(ratio_sum / npair, 3), max_maze_over_manhattan=round(maxratio, 2),
        pairs_manhattan_le4_maze_ge20=mclose_far,
    )


if __name__ == '__main__':
    d = sys.argv[1]
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith('.txt'):
            out[f[:-4]] = stats(os.path.join(d, f))
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
    keys = ['errors', 'free_cells', 'components', 'edges', 'cycle_rank', 'degree_hist', 'articulation_points', 'bridges', 'hair_cells', 'diameter', 'mean_bfs_distance', 'bipartite', 'p_to_G_dist', 'unordered_pairs_dist_ge8', 'frac_pairs_dist_ge8', 'mean_maze_over_manhattan', 'max_maze_over_manhattan', 'pairs_manhattan_le4_maze_ge20']
    for name, s in out.items():
        print(name, {k: s[k] for k in keys})
