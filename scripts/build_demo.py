"""Embed verified per-map counts and one simulator replay into the offline site."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/horizon"
CONTROLS = ROOT / "results/controls"


def payload():
    trace = json.loads((ROOT / "demo/traces.json").read_text())
    policies = json.loads((STUDY / "run.json").read_text())["policies"]
    maps = {}
    counts = {name: {} for name in policies}
    with (STUDY / "by_map_seed.csv").open() as f:
        for r in csv.DictReader(f):
            m, k, seed = r["map"], r["policy"], int(r["seed"])
            maps[m] = r["family"]
            stream = counts[k].setdefault(m, [None]*10)
            assert stream[seed] is None and int(r["episodes"]) == 200
            stream[seed] = int(r["captures"])
    assert len(maps) == len(policies) == 12
    with (STUDY / "summary.csv").open() as f:
        for r in csv.DictReader(f):
            if r["policy"] == "G4":
                continue
            by_map = counts[r["policy"]]
            assert set(by_map) == set(maps)
            assert sum(sum(v) for v in by_map.values()) == int(r["captures"])
    # The imitation teachers without any RL, replayed on the same cases by the controls study.
    counts["teacher"] = {m: [None]*10 for m in maps}
    with (CONTROLS / "teacher_by_map_seed.csv").open() as f:
        for r in csv.DictReader(f):
            assert counts["teacher"][r["map"]][int(r["seed"])] is None and int(r["episodes"]) == 200
            counts["teacher"][r["map"]][int(r["seed"])] = int(r["captures"])
    assert all(None not in v for v in counts["teacher"].values())
    found = set()
    with (STUDY / "test_episodes.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["map"] != trace["map"] or int(r["seed"]) != trace["seed"]
                    or int(r["start_id"]) != trace["start_id"]):
                continue
            k = r["policy"]
            if k in trace["policies"]:
                t = trace["policies"][k]
                assert t["captured"] == bool(int(r["captured"]))
                assert int(r["steps"]) == t["steps"] == len(t["frames"])-1
                assert t["frames"][0] == trace["initial"]
                for frame in t["frames"]:
                    assert all(trace["grid"][y][x] == "." for x,y in frame)
                found.add(k)
    assert len(found) == 4
    return dict(trace=trace, counts=counts, maps=maps)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    template = (ROOT / "demo/template.html").read_text(encoding="utf-8")
    data = json.dumps(payload(), separators=(",", ":")).replace("<", r"\u003c")
    page = template.replace("/*DATA*/null", data)
    assert page != template
    target = ROOT / "docs/index.html"
    if args.check:
        if page != target.read_text(encoding="utf-8"):
            raise SystemExit("Stale bundled demo, run python3 scripts/build_demo.py")
    else:
        target.write_text(page, encoding="utf-8")
    print("Verified 1,560 map/seed totals and four matched trajectories.")
