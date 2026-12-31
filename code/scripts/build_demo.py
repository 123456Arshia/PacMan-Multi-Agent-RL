"""Check the archived replay or build the interactive site at build/demo/index.html."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/123456Arshia/catching-pacman-unseen-maps/blob/main"
STUDY = ROOT / "results/horizon"
CONTROLS = ROOT / "results/controls"
# The JSON embedded in the published benchmark demo, independent of the HTML layout.
PAYLOAD_SHA256 = "cbd2cf486b92054862cd15dbff6c965a9b7d970d60c15836d95747f84ca1c063"


# Only these records have direct links in the paper. Keep their archive paths.
RECORDS = (
    "maps/controls/oracle/controls_open_nb_s8701.csv",
    "maps/controls/starts/controls_open_nb_s8701_test.txt",
    "maps/e3/imit_train_set.txt",
    "results/controls/DEVIATIONS.md",
    "results/controls/curves.csv",
    "results/controls/episodes.npz",
    "results/controls/review/earlier_studies.csv",
    "results/controls/review/sensitivity.csv",
    "results/controls/run.json",
    "results/controls/train.csv",
    "results/e1_training/SUMMARY.md",
    "results/e3/DEVIATIONS.md",
    "results/flow/summary.csv",
    "results/flow/toy.csv",
    "results/four_way/PROTOCOL.md",
    "results/horizon/opening_outcomes.csv",
    "results/hybrid/summary.csv",
    "results/imitm1/PROTOCOL.md",
    "results/phase2/frozen.json",
    "results/phase2/runtime.txt",
    "results/phase2/summary.csv",
    "results/rlinit/REPORT.md",
)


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
    cli.add_argument("--check", action="store_true", help="verify the demo inputs without writing HTML")
    cli.add_argument("--pages", action="store_true",
                     help="link to GitHub and a PDF hosted beside index.html")
    args = cli.parse_args()
    template = (ROOT / "demo/template.html").read_text(encoding="utf-8")
    data = json.dumps(payload(), separators=(",", ":")).replace("<", r"\u003c")
    if hashlib.sha256(data.encode()).hexdigest() != PAYLOAD_SHA256:
        raise SystemExit("The replay or map totals differ from the published demo.")
    if template.count("/*DATA*/null") != 1:
        raise SystemExit("The demo needs exactly one data placeholder.")
    page = template.replace("/*DATA*/null", data)
    target = ROOT / "build/demo/index.html"
    for name in ("paper.pdf", "GUIDE.md", "results/README.md", "results/capture_timing.csv"):
        link = f'href="../../{name}"'
        if link not in template or not (ROOT.parent / name).is_file():
            raise SystemExit(f"Missing demo link or file for {name}")
        if args.pages:
            destination = name if name == "paper.pdf" else f"{GITHUB}/{name}"
        else:
            destination = f"../../../{name}"
        page = page.replace(link, f'href="{destination}"')
    for name in RECORDS:
        source = ROOT / name
        if not source.is_file():
            raise SystemExit(f"Missing paper record {name}. Run prepare.py first.")
        if args.pages and not args.check:
            record = target.parent / "records" / name
            record.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, record)
    if not args.check:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")
        print("Wrote", target.relative_to(ROOT))
    print("Verified 1,560 map/seed totals and four matched trajectories.")
