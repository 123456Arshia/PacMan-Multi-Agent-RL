#!/usr/bin/env python3
"""Generate 20x29 Pac-Man maps for training and testing (run with python3 -I; stdlib + numpy).

Output format (as maps/*.txt): 20 lines of 29 characters, '1' wall, '0' free, one 'p' (Pac-Man
default start) and four 'G' (ghost default starts), followed by '#' comment lines that record the
family, seed, border variant and statistics. pm::Maze reads only the first 20 lines.

Families
  maze   braid maze: a perfect maze carved on the odd-cell lattice (1-wide corridors), most dead
         ends then removed by opening a wall to a neighbouring lattice cell (loops).
  rooms  rooms 4-8 cells wide and 3-6 high (BSP partition with 1-cell walls), a connected subset of them
         opened, adjacent open rooms joined by 1-2 cell doors, a few interior pillars.
  open   open arena (a sub-rectangle of the grid) with 20-35% of its cells covered by random
         wall blocks and pillars; the rest of the grid is solid.

Border variants
  yes  solid outer wall (no wrap edges).
  no   borderless: the layout is generated on the torus, so the outer ring is free in places and
       moving off an edge re-enters on the opposite edge wherever both edge cells are free
       (the simulator's wrap rule). At least two horizontal and two vertical wrap edges.

Constraints (a candidate that fails them is redrawn from the same seeded stream, and the map is
dropped after too many attempts): all free cells form one connected component (4-neighbourhood
with wrap edges), 110 <= n <= 260 free cells, no free cell without a free neighbour.

Determinism: the stream of a map is random.Random seeded from SHA-256 of "family|border|seed", so
a (family, border, seed) triple always gives the same file.

Usage
  gen_maps.py --family maze --border no --seed 7 --out maps/gen/maze_nb_s0007.txt
  gen_maps.py --batch --out-dir maps/gen [--families maze,rooms,open] [--borders yes,no]
              [--count 10] [--seed-start 1]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import sys
from collections import deque

import numpy as np

ROWS, COLS = 20, 29
N_MIN, N_MAX = 110, 260
MIN_START_DIST = 8
MAX_ATTEMPTS = 400
FAMILIES = ("maze", "rooms", "open")
GENERATOR = "gen_maps.py v1"
INFO = {}  # extra per-map details written as a comment line (reset for every candidate)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def map_rng(family: str, border: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"{family}|{border}|{seed}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


# ------------------------------------------------------------------ geometry (simulator rules)


def neighbours(free: np.ndarray, r: int, c: int):
    """Free 4-neighbours of (r, c) with the simulator's wrap rule: a move off an edge re-enters
    on the opposite edge if that cell is free (bordered maps have no free edge cells)."""
    for dr, dc in DIRS:
        rr, cc = (r + dr) % ROWS, (c + dc) % COLS
        if free[rr, cc]:
            yield rr, cc


def bfs(free: np.ndarray, src) -> np.ndarray:
    dist = np.full((ROWS, COLS), -1, dtype=np.int32)
    dist[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for rr, cc in neighbours(free, r, c):
            if dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1
                q.append((rr, cc))
    return dist


def free_cells(free: np.ndarray):
    return [(int(r), int(c)) for r, c in zip(*np.nonzero(free))]


def connected(free: np.ndarray) -> bool:
    cells = free_cells(free)
    if not cells:
        return False
    return int((bfs(free, cells[0]) >= 0).sum()) == len(cells)


def wrap_edges(free: np.ndarray):
    h = int(np.sum(free[:, 0] & free[:, COLS - 1]))
    v = int(np.sum(free[0, :] & free[ROWS - 1, :]))
    return h, v


def degrees(free: np.ndarray) -> np.ndarray:
    deg = np.zeros((ROWS, COLS), dtype=np.int32)
    for r, c in free_cells(free):
        deg[r, c] = sum(1 for _ in neighbours(free, r, c))
    return deg


def check(free: np.ndarray, border: str) -> str:
    """Empty string if the map satisfies every constraint, otherwise the first violation."""
    n = int(free.sum())
    if not N_MIN <= n <= N_MAX:
        return f"n={n} outside [{N_MIN}, {N_MAX}]"
    if border == "yes":
        if free[0, :].any() or free[-1, :].any() or free[:, 0].any() or free[:, -1].any():
            return "bordered map with a free border cell"
    else:
        h, v = wrap_edges(free)
        if h < 2 or v < 2:
            return f"too few wrap edges (h={h}, v={v})"
    if not connected(free):
        return "more than one free component"
    if (degrees(free)[free] == 0).any():
        return "isolated free cell"
    return ""


# ------------------------------------------------------------------ family: braid maze


def gen_maze(rng: random.Random, border: str) -> np.ndarray:
    """Perfect maze on the lattice, then braided.

    Bordered: lattice cells at odd rows 1..17 and odd columns 1..27; passages between lattice
    neighbours are the cells between them. Borderless (torus): lattice rows 0, 2, ..., 18 with the
    passage row 19 joining row 18 to row 0 across the edge, lattice columns 0, 2, ..., 26 with the
    two-cell passage (27, 28) joining column 26 to column 0 across the edge."""
    torus = border == "no"
    if torus:
        lrows, lcols = list(range(0, 19, 2)), list(range(0, 27, 2))
    else:
        lrows, lcols = list(range(1, 18, 2)), list(range(1, 28, 2))
    LR, LC = len(lrows), len(lcols)

    # Block a random fraction of the lattice as rectangular clusters to keep n in range.
    blocked = np.zeros((LR, LC), dtype=bool)
    target_blocked = rng.uniform(0.12, 0.30) * LR * LC
    while blocked.sum() < target_blocked:
        h, w = rng.randint(1, 2), rng.randint(1, 3)
        r0, c0 = rng.randrange(LR), rng.randrange(LC)
        for i in range(h):
            for j in range(w):
                rr, cc = r0 + i, c0 + j
                if torus:
                    blocked[rr % LR, cc % LC] = True
                elif rr < LR and cc < LC:
                    blocked[rr, cc] = True

    def lat_nbrs(i, j):
        for di, dj in DIRS:
            ii, jj = i + di, j + dj
            if torus:
                ii, jj = ii % LR, jj % LC
            elif not (0 <= ii < LR and 0 <= jj < LC):
                continue
            if not blocked[ii, jj]:
                yield ii, jj, di, dj

    def passage(i, j, di, dj):
        """Grid cells strictly between lattice cell (i, j) and its neighbour in direction (di, dj)."""
        r, c = lrows[i], lcols[j]
        if di:
            return [((r + di) % ROWS, c)]
        # Horizontal: one cell, or the two-cell seam passage (27, 28) on the torus.
        if torus and ((j == LC - 1 and dj == 1) or (j == 0 and dj == -1)):
            return [(r, 27), (r, 28)]
        return [(r, (c + dj) % COLS)]

    free = np.zeros((ROWS, COLS), dtype=bool)
    open_cells = [(i, j) for i in range(LR) for j in range(LC) if not blocked[i, j]]
    if not open_cells:
        return free
    start = rng.choice(open_cells)
    # Iterative randomised DFS (recursive backtracker) over the unblocked lattice.
    links = {cell: set() for cell in open_cells}
    seen = {start}
    stack = [start]
    while stack:
        i, j = stack[-1]
        options = [(ii, jj, di, dj) for ii, jj, di, dj in lat_nbrs(i, j) if (ii, jj) not in seen]
        if not options:
            stack.pop()
            continue
        ii, jj, di, dj = rng.choice(options)
        links[(i, j)].add((di, dj))
        links[(ii, jj)].add((-di, -dj))
        seen.add((ii, jj))
        stack.append((ii, jj))

    # Braid: remove most dead ends by linking each to a further neighbour (prefer dead ends).
    braid_p = rng.uniform(0.70, 0.95)
    cells = sorted(seen)
    rng.shuffle(cells)
    for i, j in cells:
        if len(links[(i, j)]) != 1 or rng.random() >= braid_p:
            continue
        options = [
            (ii, jj, di, dj)
            for ii, jj, di, dj in lat_nbrs(i, j)
            if (ii, jj) in seen and (di, dj) not in links[(i, j)]
        ]
        if not options:
            continue
        dead = [o for o in options if len(links[(o[0], o[1])]) == 1]
        ii, jj, di, dj = rng.choice(dead or options)
        links[(i, j)].add((di, dj))
        links[(ii, jj)].add((-di, -dj))

    for i, j in seen:
        free[lrows[i], lcols[j]] = True
        for di, dj in links[(i, j)]:
            for cell in passage(i, j, di, dj):
                free[cell] = True
    return free


# ------------------------------------------------------------------ family: rooms


ROOM_H = (3, 6)  # room height range (cells)
ROOM_W = (4, 8)  # room width range (cells)


def bsp(r0, c0, h, w, rng, out):
    """Split the rectangle (r0, c0, h, w) by 1-cell walls into leaves (rooms) whose height is in
    ROOM_H and width in ROOM_W."""
    split_rows, split_cols = h > ROOM_H[1], w > ROOM_W[1]
    if not split_rows and not split_cols:
        out.append((r0, c0, h, w))
        return
    if split_rows and split_cols:
        horizontal = rng.random() < h / (h + w)
    else:
        horizontal = split_rows
    if horizontal:
        a = rng.randint(ROOM_H[0], h - 1 - ROOM_H[0])
        bsp(r0, c0, a, w, rng, out)
        bsp(r0 + a + 1, c0, h - a - 1, w, rng, out)
    else:
        a = rng.randint(ROOM_W[0], w - 1 - ROOM_W[0])
        bsp(r0, c0, h, a, rng, out)
        bsp(r0, c0 + a + 1, h, w - a - 1, rng, out)


def gen_rooms(rng: random.Random, border: str) -> np.ndarray:
    """BSP rooms. Bordered: the interior rows 1..18 x cols 1..27. Borderless (torus): rows 0..18 x
    cols 0..27 with the wall row 19 and wall column 28 separating the last rooms from the first
    ones across the edges, so doors placed there are wrap edges."""
    torus = border == "no"
    leaves = []
    if torus:
        bsp(0, 0, ROWS - 1, COLS - 1, rng, leaves)
    else:
        bsp(1, 1, ROWS - 2, COLS - 2, rng, leaves)

    # Shared walls between leaves: (leaf a, leaf b, list of door-candidate cells).
    def span(lo, length, period):
        return [(lo + k) % period for k in range(length)]

    walls = {}
    for a, (ra, ca, ha, wa) in enumerate(leaves):
        rows_a, cols_a = set(span(ra, ha, ROWS)), set(span(ca, wa, COLS))
        for b, (rb, cb, hb, wb) in enumerate(leaves):
            if b == a:
                continue
            rows_b, cols_b = set(span(rb, hb, ROWS)), set(span(cb, wb, COLS))
            # b directly below a: the wall row is ra + ha (mod ROWS on the torus).
            wall_r = ra + ha
            below = (rb == (wall_r + 1) % ROWS) if torus else (rb == wall_r + 1)
            if below:
                overlap = sorted(cols_a & cols_b)
                if overlap:
                    walls[(a, b)] = [(wall_r % ROWS, c) for c in overlap]
            wall_c = ca + wa
            right = (cb == (wall_c + 1) % COLS) if torus else (cb == wall_c + 1)
            if right:
                overlap = sorted(rows_a & rows_b)
                if overlap:
                    walls[(a, b)] = [(r, wall_c % COLS) for r in overlap]
    adj = {i: [] for i in range(len(leaves))}
    for a, b in walls:
        adj[a].append(b)
        adj[b].append(a)

    # Open a connected subset of rooms, grown from a random room up to a free-cell budget.
    budget = rng.randint(150, 235)
    opened = []
    start = rng.randrange(len(leaves))
    frontier = [start]
    in_set = {start}
    cells = 0
    while frontier:
        k = frontier.pop(rng.randrange(len(frontier)))
        size = leaves[k][2] * leaves[k][3]
        if cells + size > budget and opened:
            continue
        opened.append(k)
        cells += size
        for nb in adj[k]:
            if nb not in in_set:
                in_set.add(nb)
                frontier.append(nb)

    free = np.zeros((ROWS, COLS), dtype=bool)
    for k in opened:
        r0, c0, h, w = leaves[k]
        for r in span(r0, h, ROWS):
            for c in span(c0, w, COLS):
                free[r, c] = True

    # Doors: a spanning tree of the opened rooms plus some extra doors (loops).
    open_set = set(opened)
    pairs = [(a, b) for (a, b) in walls if a in open_set and b in open_set]
    rng.shuffle(pairs)
    parent = {k: k for k in opened}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    extra_p = rng.uniform(0.35, 0.75)
    door_cells = set()
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra == rb and rng.random() >= extra_p:
            continue
        parent[ra] = rb
        cand = walls[(a, b)]
        width = 2 if len(cand) >= 4 and rng.random() < 0.4 else 1
        s = rng.randrange(len(cand) - width + 1)
        for cell in cand[s : s + width]:
            free[cell] = True
            door_cells.add(cell)

    # Pillars: single wall cells strictly inside rooms at least 5 x 5, away from doors and each
    # other, so they never disconnect a room.
    for k in opened:
        r0, c0, h, w = leaves[k]
        if h < 5 or w < 5:
            continue
        for _ in range(rng.randint(0, 2)):
            r = (r0 + rng.randint(1, h - 2)) % ROWS
            c = (c0 + rng.randint(1, w - 2)) % COLS
            near = [((r + dr) % ROWS, (c + dc) % COLS) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
            if any(not free[x] for x in near if x != (r, c)) or any(x in door_cells for x in near):
                continue
            free[r, c] = False
    return free


# ------------------------------------------------------------------ family: open arena


def gen_open(rng: random.Random, border: str) -> np.ndarray:
    """An arena rectangle with 20-35% of its cells covered by random blocks and pillars.
    Bordered: the arena lies inside the outer wall. Borderless: the arena is placed on the torus
    so that it straddles both edges (it wraps horizontally and vertically)."""
    torus = border == "no"
    frac = rng.uniform(0.20, 0.35)
    target_n = rng.randint(140, 240)
    area = target_n / (1.0 - frac)
    max_h, max_w = (ROWS, COLS - 1) if torus else (ROWS - 2, COLS - 2)
    h = min(max_h, max(9, int(round((area * rng.uniform(0.45, 0.75)) ** 0.5))))
    w = min(max_w, max(10, int(round(area / h))))
    if torus:
        # Straddle the seams: the arena covers rows r0..r0+h-1 (mod 20) with the seam inside.
        r0 = (ROWS - rng.randint(2, h - 2)) % ROWS if h < ROWS else 0
        c0 = (COLS - rng.randint(2, w - 2)) % COLS
    else:
        r0 = rng.randint(1, ROWS - 1 - h)
        c0 = rng.randint(1, COLS - 1 - w)
    arena = np.zeros((ROWS, COLS), dtype=bool)
    for i in range(h):
        for j in range(w):
            arena[(r0 + i) % ROWS, (c0 + j) % COLS] = True
    free = arena.copy()
    cells = free_cells(arena)
    want_walls = int(round(frac * len(cells)))
    shapes = [(1, 1)] * 4 + [(1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2)]
    placed, tries = 0, 0
    while placed < want_walls and tries < 4000:
        tries += 1
        sh, sw = rng.choice(shapes)
        r, c = rng.choice(cells)
        block = [((r + i) % ROWS, (c + j) % COLS) for i in range(sh) for j in range(sw)]
        if not all(arena[x] and free[x] for x in block):
            continue
        if placed + len(block) > int(0.35 * len(cells)):
            continue
        for x in block:
            free[x] = False
        # Keep one component and no isolated cell; undo otherwise.
        ok = connected(free)
        if ok:
            for x in block:
                for dr, dc in DIRS:
                    y = ((x[0] + dr) % ROWS, (x[1] + dc) % COLS)
                    if free[y] and not any(True for _ in neighbours(free, *y)):
                        ok = False
        if not ok:
            for x in block:
                free[x] = True
            continue
        placed += len(block)
    if placed < 0.20 * len(cells):
        return np.zeros((ROWS, COLS), dtype=bool)  # rejected by check() (n = 0): redraw
    INFO["arena"] = f"arena {h}x{w} wall_frac_target {frac:.3f} wall_frac {placed / len(cells):.3f}"
    return free


GENERATORS = {"maze": gen_maze, "rooms": gen_rooms, "open": gen_open}


# ------------------------------------------------------------------ starts and output


def choose_starts(free: np.ndarray, rng: random.Random):
    """Pac-Man default start: a random free cell; ghosts: four distinct cells at maze distance
    >= 8 from it (the protocol-R minimum)."""
    cells = free_cells(free)
    for _ in range(100):
        p = rng.choice(cells)
        d = bfs(free, p)
        far = [x for x in cells if d[x] >= MIN_START_DIST]
        if len(far) >= 4:
            return p, rng.sample(far, 4)
    return None


def render(free, pac, ghosts, family, border, seed, attempt) -> str:
    rows = [["0" if free[r, c] else "1" for c in range(COLS)] for r in range(ROWS)]
    rows[pac[0]][pac[1]] = "p"
    for r, c in ghosts:
        rows[r][c] = "G"
    n = int(free.sum())
    h, v = wrap_edges(free)
    deg = degrees(free)[free]
    lines = ["".join(row) for row in rows]
    lines.append(f"# family F_{family} seed {seed} border {border}")
    lines.append(
        f"# n {n} walls {1 - n / (ROWS * COLS):.3f} wrap_edges {h + v} (h {h} v {v}) "
        f"dead_ends {int((deg == 1).sum())} junctions {int((deg >= 3).sum())}"
    )
    if "arena" in INFO:
        lines.append(f"# {INFO['arena']}")
    lines.append(f"# generator {GENERATOR} attempt {attempt}")
    return "\n".join(lines) + "\n"


def generate(family: str, border: str, seed: int):
    """Returns (text, attempt) or (None, reason) if every attempt failed."""
    rng = map_rng(family, border, seed)
    reason = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        INFO.clear()
        free = GENERATORS[family](rng, border)
        reason = check(free, border)
        if reason:
            continue
        starts = choose_starts(free, rng)
        if starts is None:
            reason = "no default starts at distance >= 8"
            continue
        return render(free, starts[0], starts[1], family, border, seed, attempt), attempt
    return None, reason


def file_name(family: str, border: str, seed: int) -> str:
    return f"{family}_{'b' if border == 'yes' else 'nb'}_s{seed:04d}.txt"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--family", choices=FAMILIES + tuple("F_" + f for f in FAMILIES))
    ap.add_argument("--border", choices=("yes", "no"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", help="output file (single map)")
    ap.add_argument("--batch", action="store_true", help="emit many maps into --out-dir")
    ap.add_argument("--out-dir", default="maps/gen")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--borders", default="yes,no")
    ap.add_argument("--count", type=int, default=10, help="maps per (family, border) in --batch")
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args(argv)

    if not args.batch:
        if args.family is None or args.border is None or args.seed is None or args.out is None:
            ap.error("--family, --border, --seed and --out are required without --batch")
        family = args.family.removeprefix("F_")
        text, info = generate(family, args.border, args.seed)
        if text is None:
            print(f"gen_maps: {family} border {args.border} seed {args.seed}: dropped ({info})",
                  file=sys.stderr)
            return 1
        if os.path.exists(args.out) and not args.force:
            print(f"gen_maps: {args.out} exists (use --force)", file=sys.stderr)
            return 1
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="\n") as f:
            f.write(text)
        print(args.out)
        return 0

    families = [f.removeprefix("F_") for f in args.families.split(",") if f]
    borders = [b for b in args.borders.split(",") if b]
    for f in families:
        if f not in FAMILIES:
            ap.error(f"unknown family {f}")
    for b in borders:
        if b not in ("yes", "no"):
            ap.error(f"unknown border {b}")
    os.makedirs(args.out_dir, exist_ok=True)
    manifest = []
    dropped = 0
    for family in families:
        for border in borders:
            for seed in range(args.seed_start, args.seed_start + args.count):
                path = os.path.join(args.out_dir, file_name(family, border, seed))
                text, info = generate(family, border, seed)
                if text is None:
                    dropped += 1
                    print(f"gen_maps: {path}: dropped ({info})", file=sys.stderr)
                    continue
                if os.path.exists(path) and not args.force:
                    with open(path) as f:
                        if f.read() != text:
                            print(f"gen_maps: {path} exists with other contents (use --force)",
                                  file=sys.stderr)
                            return 1
                with open(path, "w", newline="\n") as f:
                    f.write(text)
                stats = text.splitlines()[21].split()
                manifest.append(
                    [os.path.basename(path), "F_" + family, border, str(seed), stats[2], stats[4],
                     stats[6], hashlib.sha256(text.encode()).hexdigest()]
                )
    with open(os.path.join(args.out_dir, "MANIFEST.tsv"), "w", newline="\n") as f:
        f.write("file\tfamily\tborder\tseed\tn\twall_frac\twrap_edges\tsha256\n")
        for row in manifest:
            f.write("\t".join(row) + "\n")
    print(f"gen_maps: wrote {len(manifest)} maps to {args.out_dir} ({dropped} dropped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
