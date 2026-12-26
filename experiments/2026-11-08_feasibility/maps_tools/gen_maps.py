"""Generate the designed 20x29 maps (wf2). Run: python3 -I gen_maps.py <out_dir>
Each map starts as all walls; corridors/rooms are carved with helpers. Output: 20 lines of 29 chars,
'1' wall, '0' free, one 'p', four 'G'."""
import sys, os

H, W = 20, 29


def blank():
    return [['1'] * W for _ in range(H)]


def rect(g, r0, r1, c0, c1, ch='0'):  # inclusive
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            g[r][c] = ch


def hl(g, r, c0, c1, ch='0'):
    rect(g, r, r, min(c0, c1), max(c0, c1), ch)


def vl(g, c, r0, r1, ch='0'):
    rect(g, min(r0, r1), max(r0, r1), c, c, ch)


def ring(g, r0, r1, c0, c1):
    hl(g, r0, c0, c1); hl(g, r1, c0, c1); vl(g, c0, r0, r1); vl(g, c1, r0, r1)


def place(g, p, ghosts):
    for (r, c) in [p] + list(ghosts):
        assert g[r][c] == '0', (r, c, g[r][c])
    g[p[0]][p[1]] = 'p'
    for (r, c) in ghosts:
        g[r][c] = 'G'


# ---------------- F-debug: open arena with six 2x2 pillars ----------------
def arena():
    g = blank()
    rect(g, 1, 18, 1, 27)
    for r in (5, 13):
        for c in (6, 13, 21):
            rect(g, r, r + 1, c, c + 1, '1')
    place(g, (17, 14), [(2, 12), (2, 13), (2, 15), (2, 16)])
    return g


# ---------------- F-branch: serpentine + fishbone tree, one big loop ----------------
def branch():
    g = blank()
    # left serpentine, corridors every 3 rows, cols 1..11
    rows = [1, 4, 7, 10, 13, 16]
    for r in rows:
        hl(g, r, 1, 11)
    for i in range(len(rows) - 1):
        c = 11 if i % 2 == 0 else 1
        vl(g, c, rows[i], rows[i + 1])
    # one-cell dead-end teeth hanging into the 2-thick wall bands
    for (r, c) in [(2, 5), (5, 8), (8, 4), (11, 7), (14, 4), (15, 8)]:
        g[r][c] = '0'
    # bottom link: row 16 corridor drops at col 1 to row 18, row 18 runs to the trunk
    vl(g, 1, 16, 18)
    hl(g, 18, 1, 19)
    # top link: row 1 corridor runs from serpentine to trunk
    hl(g, 1, 11, 19)
    # trunk at col 19 rows 1..18
    vl(g, 19, 1, 18)
    # fishbone right of trunk: ribs at rows 3,7,11,15 (cols 20..27) with stubs
    for r in (3, 7, 11, 15):
        hl(g, r, 20, 27)
    for (c, r0, r1) in [(22, 4, 5), (26, 1, 2), (22, 8, 9), (27, 8, 9), (24, 12, 13), (21, 16, 18), (26, 16, 18), (25, 4, 5)]:
        vl(g, c, r0, r1)
    hl(g, 18, 21, 24)       # foot off the (21,16..18) stub -> L-shaped dead end
    # ribs left of trunk (cols 14..18) at rows 4, 9, 14 with stubs; separator col 12-13 walls
    for r in (4, 9, 14):
        hl(g, r, 14, 18)
    for (c, r0, r1) in [(14, 5, 7), (17, 5, 6), (16, 10, 12), (14, 15, 16)]:
        vl(g, c, r0, r1)
    hl(g, 7, 14, 16)        # hook dead end
    place(g, (10, 6), [(17, 19), (18, 18), (18, 17), (18, 16)])
    return g


# ---------------- F-loops: three large loops joined by short links ----------------
def loops(variant='a'):
    g = blank()
    ring(g, 1, 18, 1, 9)      # loop A (left, tall)
    ring(g, 1, 8, 12, 27)     # loop B (top right)
    ring(g, 11, 18, 12, 27)   # loop C (bottom right)
    if variant == 'a':
        hl(g, 4, 10, 11)      # A-B link (2 cells)
        hl(g, 15, 10, 11)     # A-C link
        vl(g, 20, 9, 10)      # B-C link
        place(g, (9, 1), [(1, 24), (1, 26), (2, 27), (4, 27)])
    else:  # validation variant: links moved, one ring pinched by a cross-bar
        hl(g, 6, 10, 11)      # A-B link lower
        hl(g, 13, 10, 11)     # A-C link higher
        vl(g, 16, 9, 10)      # B-C link moved left
        hl(g, 9, 2, 8)        # cross-bar splitting loop A into two smaller loops
        place(g, (14, 27), [(1, 3), (1, 5), (3, 1), (5, 1)])
    return g


# ---------------- F-chokepoints: six rooms in a ring, 2-cell doors ----------------
def choke():
    g = blank()
    rect(g, 1, 8, 1, 8)       # TL room 8x8
    rect(g, 1, 7, 11, 18)     # TM 7x8
    rect(g, 1, 8, 21, 27)     # TR 8x7
    rect(g, 11, 18, 1, 7)     # BL 8x7
    rect(g, 12, 18, 10, 18)   # BM 7x9
    rect(g, 11, 18, 21, 27)   # BR 8x7
    # pillars inside two rooms
    rect(g, 4, 5, 4, 5, '1')
    rect(g, 14, 15, 13, 15, '1')
    # doors (each a 2-cell corridor through a 2-thick wall)
    hl(g, 3, 9, 10)           # TL-TM
    hl(g, 5, 19, 20)          # TM-TR
    vl(g, 24, 9, 10)          # TR-BR
    hl(g, 16, 19, 20)         # BR-BM
    hl(g, 13, 8, 9)           # BL-BM
    vl(g, 3, 9, 10)           # TL-BL
    place(g, (15, 4), [(3, 25), (3, 26), (6, 25), (6, 26)])
    return g


MAPS = {
    'arena_pillars': arena,
    'branch_a': branch,
    'loops_a': lambda: loops('a'),
    'loops_b': lambda: loops('b'),
    'choke_rooms': choke,
}

if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, fn in MAPS.items():
        g = fn()
        txt = '\n'.join(''.join(r) for r in g) + '\n'
        with open(os.path.join(out, name + '.txt'), 'w') as f:
            f.write(txt)
        print(name)
        print(txt)
