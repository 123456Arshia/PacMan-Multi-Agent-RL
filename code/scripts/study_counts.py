"""Read the final study's paired capture counts and verify the P5 demo without NumPy."""
import csv
import json
import math
from pathlib import Path
from zipfile import ZipFile

from pursuit_figure import array, check_game
from replay_provenance import verify_files

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/controls"
MAPS = ROOT / "maps/controls"
EVADERS = ("P5", "P5eta:0.1", "P3")
REPLAYED = ("teacher", "hybrid_n5")


def _check_replay(name, trace, offsets, steps, captured):
    """Check the opening, legal moves, final contact and archived seed-zero outcome."""
    start = trace["start_id"]
    if (trace["map"] != name or trace["seed"] != 0 or type(start) is not int
            or not 0 <= start < 100 or set(trace["policies"]) != set(REPLAYED)):
        raise ValueError(f"Wrong replay selection for {name}")
    grid = (MAPS / f"test/{name}.txt").read_text().splitlines()[:20]
    walls = ["".join("#" if c == "1" else "." for c in row) for row in grid]
    lines = (MAPS / f"starts/{name}_test.txt").read_text().splitlines()
    row, = [list(map(int, line.split())) for line in lines if line.startswith(f"{start} ")]
    opening = [[row[i+1], row[i]] for i in (1, 3, 5)]
    if trace["grid"] != walls or trace["initial"] != opening:
        raise ValueError(f"Wrong map or opening for {name}")
    for policy, game in trace["policies"].items():
        i = offsets[policy][0] + start
        frames = game["frames"]
        if (game["steps"] != steps[i] or game["captured"] is not bool(captured[i])
                or len(frames) != steps[i] + 1 or frames[0] != opening
                or any(len(frame) != 3 for frame in frames)):
            raise ValueError(f"Replay differs from archive for {name}, {policy}, start {start}")
        # The demo uses x,y. The original pursuit checker expects row,column.
        positions = [[[y, x] for x, y in frame] for frame in frames]
        try:
            check_game(dict(game, positions=positions, moves=game["steps"]), grid, 100)
        except SystemExit as error:
            raise ValueError(f"Invalid replay for {name}, {policy}: {error}") from error


def _check_tables(counts, policies):
    """Compare the exact integer counts with each published rate (three decimals)."""
    families = {family: [m for m in counts if m.split("_")[1] == family]
                for family in ("maze", "rooms", "open")}
    if any(len(maps) != 12 for maps in families.values()):
        raise ValueError("Expected 12 maps in each family")
    for file, groups in (
        ("capture.csv", {("P5", ""): counts}),
        ("by_family.csv", {("P5", family): maps for family, maps in families.items()}),
        ("evaders.csv", {(evader, ""): counts for evader in EVADERS}),
    ):
        pending = {(group, policy) for group in groups for policy in policies}
        with (DATA / file).open() as stream:
            for row in csv.DictReader(stream):
                if row["split"] != "new36" or row["budget"] == "48" or row["controller"] == "G4":
                    continue
                policy = "teacher" if row["controller"] == "greedy" else row["controller"]
                group = row.get("evader", "P5"), row.get("family", "")
                if (group, policy) not in pending:
                    raise ValueError(f"Unexpected row in {file} for {group}, {policy}")
                pending.remove((group, policy))
                maps = groups[group]
                wins = sum(sum(counts[m][group[0]][policy]) for m in maps)
                pct = wins / (len(maps) * 10)  # 100 starts per seed
                # In evaders.csv the budget refers to the comparison, even for the teachers.
                budget = "0" if policy in ("teacher", "repeat") and file != "evaders.csv" else "192"
                if (row["budget"] != budget or int(row.get("maps", len(maps))) != len(maps)
                        or not math.isclose(pct, float(row["capture_pct"]), abs_tol=0.0005)):
                    raise ValueError(f"Wrong rate in {file} for {group}, {policy}")
        if pending:
            raise ValueError(f"Missing rows in {file}: {sorted(pending)}")


def load_counts(replays=None):
    """Return counts[map][evader][policy][seed] over the 100 starts in each cell."""
    verify_files(DATA, ("episodes.npz", "run.json"))
    run = json.loads((DATA / "run.json").read_text())
    policies = {"teacher": "teacher/greedy/0", "repeat": "teacher/repeat/0"}
    policies.update({arm: f"controls/{arm}/192" for arm in run["arms"]})
    lines = (MAPS / "test_set.txt").read_text().splitlines()
    names = [Path(line.split()[0]).stem for line in lines if line and not line.startswith("#")]
    counts = {name: {} for name in names}
    if len(names) != 36 or len(counts) != 36 or len(policies) != 16:
        raise ValueError("Expected 36 test maps and 16 policies")
    if replays is not None and set(replays) != set(counts):
        raise ValueError("Expected exactly one replay per test map")

    with ZipFile(DATA / "episodes.npz") as archive:
        index, models, steps, captured = (array(archive, key)
                                          for key in ("index", "models", "steps", "captured"))
    pending = {(name, evader) for name in counts for evader in EVADERS}
    model = first = 0
    for block in json.loads(index[0]):
        n, size = block["starts"], block["models"]
        roster = models[model:model+size]
        base = first
        model += size
        first += n * size
        if block["suite"] != "controls" or block["split"] != "controls":
            continue
        name, evader = block["map"], block["evader"]
        if (name, evader) not in pending or n != 100 or len(set(roster)) != size:
            raise ValueError(f"Invalid episode block for {name}, {evader}")
        pending.remove((name, evader))
        locations = {key: base + i*n for i, key in enumerate(roster)}
        offsets = {k: [locations[f"{prefix}/{s}"] for s in range(10)]
                   for k, prefix in policies.items()}
        counts[name][evader] = {k: [sum(captured[i:i+n]) for i in starts]
                                for k, starts in offsets.items()}
        if replays is not None and evader == "P5":
            _check_replay(name, replays[name], offsets, steps, captured)
    if pending or model != len(models) or first != len(steps) or first != len(captured):
        raise ValueError("Incomplete or misaligned episode archive")
    _check_tables(counts, policies)
    return counts
