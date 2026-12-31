#!/usr/bin/env python3
"""Draw build/demo/pursuit.gif for one start played by the exact solver and the trained teacher.

Run python3 scripts/pursuit_figure.py to redraw it from demo/pursuit.json (needs Pillow
and Matplotlib, the latter only for its font). With --check, the standard library is enough:
every step must be a legal move, the teacher's result must match the archive, and the solver must
catch P5 within the archived guarantee. Only pursuit_replay.py --check also tests P5's own moves.

scripts/pursuit_replay.py made the JSON. The teacher is results/phase2/models/gnn_il_s0.pt,
played greedily. The solver plays the lowest-numbered of its best joint moves. Both games use
P5's archived random stream for ties.

The first frame of the GIF shows the results, for viewers that display only one frame. The
empty wall rows below the map's border are not drawn.
"""
import argparse
import ast
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "demo/pursuit.json"
DEST = ROOT / "build/demo/pursuit.gif"
# The trajectory digest embedded in the original published GIF.
TRAJECTORY_SHA256 = "e1274e41203a0d7dd3ea8de4dcbcda5dd07c7453409579e3cf6b711a80806d20"
MOVE_MS, START_MS, END_MS = 100, 900, 2500

INK, MUTED, PAPER, FLOOR, WALL = "#172E43", "#50697D", "#F6F8FA", "#FFFFFF", "#5B6B79"
EVADER, HUNTERS = "#D9480F", ("#1D4F9E", "#1BA0B4")
RESULT = {True: "#0B6B5C", False: "#A93A0B"}
CELL, PAD, GAP, TOP, FOOT, TRAIL, FINE = 18, 22, 28, 54, 96, 12, 4


def caught(before, after):
    """Same rule as captures() in src/sim/game.hpp: same cell, or an exchange of cells."""
    (p, *old), (q, *new) = before, after
    if q in new:
        return "same_cell"
    return "swap" if any(b == p and a == q for a, b in zip(old, new)) else None


def check_game(game, grid, limit):
    path = game["positions"]
    free = {(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v != "1"}
    for t, (before, after) in enumerate(zip(path, path[1:]), 1):
        for who, (a, b) in enumerate(zip(before, after)):
            near = {((a[0]+r) % 20, (a[1]+c) % 29) for r, c in ((-1, 0), (1, 0), (0, -1), (0, 1))}
            if who == 0:
                near.add(tuple(a))  # only the evader may stay
            if tuple(b) not in near & free:
                raise SystemExit(f"Illegal move {t}: {a} to {b}")
        end = t == game["moves"]
        if caught(before, after) != (game["capture_type"] if end else None):
            raise SystemExit(f"Wrong capture at move {t}")
    if t != game["moves"] or game["captured"] != bool(game["capture_type"]):
        raise SystemExit("Wrong number of moves")
    if t > limit or not game["captured"] and t != limit:
        raise SystemExit("Wrong final move")


def array(archive, name):
    """Read one array of an npz file, without NumPy: a list of strings, or raw bytes."""
    raw = archive.read(f"{name}.npy")
    size = int.from_bytes(raw[8:10], "little")
    kind, body = ast.literal_eval(raw[10:10+size].decode())["descr"], raw[10+size:]
    if kind.startswith("<U"):
        width = 4*int(kind[2:])
        return [body[i:i+width].decode("utf-32-le").rstrip("\0") for i in range(0, len(body), width)]
    if kind not in ("|u1", "|b1"):
        raise ValueError(kind)
    return body


def archived(data):
    """The teacher's (moves, captured) for every start of this map, and its rate on all 36 maps."""
    with zipfile.ZipFile(ROOT/"results/controls/episodes.npz") as f:
        index, models, steps, won = (array(f, k) for k in ("index", "models", "steps", "captured"))
    model = first = wins = games = 0
    for b in json.loads(index[0]):
        n = b["starts"]
        if (b["suite"], b["split"], b["evader"]) == ("controls", "controls", data["evader"]):
            i = models[model:model+b["models"]].index(f"teacher/greedy/0/{data['teacher_seed']}")
            here = slice(first+i*n, first+(i+1)*n)
            wins, games = wins+sum(won[here]), games+n
            if b["map"] == data["map"]:
                rows = list(zip(steps[here], won[here]))
        model, first = model+b["models"], first+b["models"]*n
    return rows, wins, games


def check(data):
    name, start = data["map"], data["start_id"]
    grid = (ROOT/f"maps/controls/test/{name}.txt").read_text().splitlines()[:20]
    lines = (ROOT/f"maps/controls/starts/{name}_test.txt").read_text().splitlines()
    row, = [[int(v) for v in s.split()] for s in lines if s.startswith(f"{start} ")]
    opening = [row[i:i+2] for i in (1, 3, 5)]
    solver, teacher = data["solver"], data["teacher"]
    for game in (solver, teacher):
        if game["positions"][0] != opening:
            raise SystemExit("Wrong start")
        check_game(game, grid, data["move_limit"])
        print(f"{'captured' if game['captured'] else 'timeout':<9} after {game['moves']:>3} legal moves")
    rows, wins, games = archived(data)
    if data["teacher_model"] != f"results/phase2/models/gnn_il_s{data['teacher_seed']}.pt":
        raise SystemExit("Seed and model file differ")
    if rows[start] != (teacher["moves"], teacher["captured"]):
        raise SystemExit("The teacher's result differs from the archive")
    if start != [won for _, won in rows].index(0):
        raise SystemExit("Not the teacher's first timeout on this map")
    with (ROOT/f"maps/controls/oracle/{name}.csv").open() as f:
        ref, = [r for r in csv.DictReader(f) if r["start_id"] == str(start)]
    if not solver["captured"] or not solver["moves"] <= solver["guaranteed_moves"] == int(ref["T_start"]):
        raise SystemExit("The solver missed its guarantee")
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != TRAJECTORY_SHA256:
        raise SystemExit("The trajectory differs from the published replay.")
    print(f"{name}, start {start}. Solver's guarantee: {ref['T_start']} moves. Archived teacher: "
          f"{sum(w for _, w in rows)}/{len(rows)} on this map, {wins}/{games} on all maps")


def draw(data):
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
    fonts = Path(matplotlib.get_data_path())/"fonts/ttf"
    font = {k: ImageFont.truetype(fonts/f"DejaVuSans{b}.ttf", s)
            for k, b, s in (("title", "-Bold", 25), ("strong", "-Bold", 21), ("text", "", 20))}
    grid = (ROOT/f"maps/controls/test/{data['map']}.txt").read_text().splitlines()[:20]
    grid = grid[:max(r for r, row in enumerate(grid) if "0" in row or "G" in row)+2]
    wide, high = CELL*29, CELL*len(grid)
    size = (2*(PAD+wide)+GAP, TOP+high+FOOT)
    lefts = (PAD, PAD+wide+GAP)

    def mix(color, share):
        a, b = (tuple(int(c[i:i+2], 16) for i in (1, 3, 5)) for c in (color, FLOOR))
        return tuple(round(share*x+(1-share)*y) for x, y in zip(a, b))

    def piece(d, who, x, y, half):
        box = [x-half, y-half, x+half, y+half]
        if who == 0:
            d.ellipse(box, fill=EVADER)
        else:
            d.rounded_rectangle(box, radius=half*.35, fill=HUNTERS[who-1])

    def board(game, t):
        """One map at FINE times the final size, with fading trails under the three players."""
        k = CELL*FINE
        im = Image.new("RGB", (29*k, len(grid)*k), FLOOR)
        d = ImageDraw.Draw(im)
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                if v == "1":
                    d.rectangle([c*k, r*k, (c+1)*k-1, (r+1)*k-1], fill=WALL)
        spot = lambda cell: ((cell[1]+.5)*k, (cell[0]+.5)*k)
        path = game["positions"][max(0, t-TRAIL):t+1]
        for who, thick in ((1, .5), (2, .5), (0, .2)):
            for age in range(len(path)-1, 0, -1):
                (a, b), shade = (spot(path[i][who]) for i in (-age-1, -age)), 1-age/(TRAIL+1)
                color, half = mix(EVADER if who == 0 else HUNTERS[who-1], .12+.5*shade), thick*k/2
                if abs(a[0]-b[0])+abs(a[1]-b[1]) <= k:  # do not draw across a wrapping edge
                    d.rectangle([min(a[0], b[0])-half, min(a[1], b[1])-half,
                                 max(a[0], b[0])+half, max(a[1], b[1])+half], fill=color)
        now = game["positions"][t]
        for who in (1, 2):
            piece(d, who, *spot(now[who]), .43*k)
        x, y = spot(now[0])
        if game["captured"] and t == game["moves"]:
            d.ellipse([x-1.15*k, y-1.15*k, x+1.15*k, y+1.15*k], outline=EVADER, width=k//6)
            d.ellipse([x-.34*k, y-.34*k, x+.34*k, y+.34*k], fill="white")
            piece(d, 0, x, y, .25*k)
        else:
            piece(d, 0, x, y, .42*k)
        return im.reduce(FINE)

    base = Image.new("RGB", size, PAPER)
    d = ImageDraw.Draw(base)
    for x, title, note in zip(lefts, ("Exact solver", "Trained teacher"),
                              ("optimal against P5", "learned from the solver")):
        d.text((x, 38), title, INK, font["title"], anchor="ls")
        d.text((x+wide, 38), note, MUTED, font["text"], anchor="rs")
    y = size[1]-24
    parts = [((0,), "evader P5 (scripted)"), ((1, 2), "two pursuers"),
             ((), f"same map, same start, {data['move_limit']} moves to catch it")]
    widths = [26*len(w)+font["text"].getlength(s) for w, s in parts]
    x = (size[0]-sum(widths)-2*44)/2
    for (who, text), w in zip(parts, widths):
        for i in who:
            icon = Image.new("RGB", (20*FINE, 20*FINE), PAPER)
            piece(ImageDraw.Draw(icon), i, 10*FINE, 10*FINE, 8*FINE)
            base.paste(icon.reduce(FINE), (round(x), y-10))
            x += 26
        d.text((x, y), text, INK, font["text"], anchor="lm")
        x += w-26*len(who)+44

    def frame(t):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for x, game in zip(lefts, (data["solver"], data["teacher"])):
            now, y = min(t, game["moves"]), TOP+high
            im.paste(board(game, now), (x, TOP))
            if now == game["moves"]:
                text = (f"caught on move {now}" if game["captured"]
                        else f"escaped: {now} moves used up")
                d.rectangle([x, y+8, x+wide-1, y+41], fill=RESULT[game["captured"]])
                d.text((x+wide/2, y+25), text, "white", font["strong"], anchor="mm")
            else:
                d.text((x, y+25), f"move {now} / {data['move_limit']}", INK, font["strong"], anchor="lm")
                a, b = x+186, x+wide-1
                d.rectangle([a, y+20, b, y+29], fill="#DDE5EA")
                if now:
                    d.rectangle([a, y+20, a+(b-a)*now/data["move_limit"], y+29], fill=MUTED)
        return im

    last = max(data[k]["moves"] for k in ("solver", "teacher"))
    frames = [frame(t) for t in (last, *range(last+1))]
    sample = Image.new("RGB", (size[0], 4*size[1]))
    for i, t in enumerate((0, 20, 60, last)):
        sample.paste(frames[t+1], (0, i*size[1]))
    palette = sample.quantize(112, method=Image.Quantize.MEDIANCUT)
    # Add the flat colors by hand. Quantizing alone tints the pale background.
    flat = [mix(c, 1) for c in (PAPER, FLOOR, WALL, INK, MUTED, EVADER, *HUNTERS, *RESULT.values())]
    palette.putpalette([v for c in flat for v in c] + palette.getpalette()[:3*112])
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    DEST.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(DEST, save_all=True, append_images=frames[1:], loop=0, interlace=False,
                   duration=[MOVE_MS, START_MS, *[MOVE_MS]*(last-1), END_MS],
                   comment=hashlib.sha256(DATA.read_bytes()).hexdigest().encode())
    print(f"{DEST.relative_to(ROOT)}: {len(frames)} frames, {size[0]}x{size[1]}, {DEST.stat().st_size:,} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--check", action="store_true", help="verify both archived games without drawing the GIF")
    args = cli.parse_args()
    game = json.loads(DATA.read_text())
    if args.check:
        check(game)
    else:
        draw(game)
