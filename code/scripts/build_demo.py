"""Verify both studies or build the offline demos in build/demo/."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from study_counts import load_counts

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
OUTPUT = ROOT / "build/demo"
PAGES = {"study.html": "index.html", "template.html": "benchmark.html"}
GITHUB = "https://github.com/123456Arshia/catching-pacman-unseen-maps/blob/main"
STUDY = ROOT / "results/horizon"
CONTROLS = ROOT / "results/controls"
# The JSON embedded in the published benchmark demo, independent of the HTML layout.
PAYLOAD_SHA256 = "cbd2cf486b92054862cd15dbff6c965a9b7d970d60c15836d95747f84ca1c063"


# The archive has outcomes but no action IDs. Pin the paths checked against the frozen models.
REPLAYS_SHA256 = "7841dde7d6bf33148b69e483c356c00ea4c6f38c533bfb15fc33349ef82a04f9"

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


def study_payload():
    raw = (DEMO / "study_replays.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != REPLAYS_SHA256:
        raise ValueError("The 36-map paths changed. Run study_replays.py --check with the frozen models.")
    replays = json.loads(raw)
    return dict(replays=replays, counts=load_counts(replays))


def render(template, dataset, pages):
    """Inline data and shared assets so either demo works directly from disk."""
    page = (DEMO / template).read_text(encoding="utf-8")
    data = json.dumps(dataset, separators=(",", ":")).replace("<", r"\u003c")
    if template == "template.html" and hashlib.sha256(data.encode()).hexdigest() != PAYLOAD_SHA256:
        raise ValueError("The replay or map totals differ from the published benchmark.")
    for marker, content in (
        ("/*DATA*/null", data),
        ('<link rel="stylesheet" href="shared.css">', f'<style>{(DEMO / "shared.css").read_text()}</style>'),
        ('<script src="replay.js"></script>', f'<script>{(DEMO / "replay.js").read_text()}</script>'),
    ):
        if page.count(marker) != 1:
            raise ValueError(f"{template} needs exactly one {marker}")
        page = page.replace(marker, content)
    for source, dest in PAGES.items():
        if f'href="{source}"' not in page:
            raise ValueError(f"Missing study link to {source}")
        page = page.replace(f'href="{source}"', f'href="{dest}"')
    for name in ("paper.pdf", "GUIDE.md", "results/README.md", "results/capture_timing.csv"):
        link = f'href="../../{name}"'
        if link not in page or not (ROOT.parent / name).is_file():
            raise ValueError(f"Missing demo link or file for {name}")
        if pages:
            destination = name if name == "paper.pdf" else f"{GITHUB}/{name}"
        else:
            destination = f"../../../{name}"
        page = page.replace(link, f'href="{destination}"')
    return page


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify both demos without writing HTML")
    cli.add_argument("--pages", action="store_true", help="link to GitHub and a PDF hosted alongside the demos")
    args = cli.parse_args()
    datasets = {"study.html": study_payload(), "template.html": payload()}
    pages = {PAGES[k]: render(k, v, args.pages) for k, v in datasets.items()}
    for name in RECORDS:
        source = ROOT / name
        if not source.is_file():
            raise SystemExit(f"Missing paper record {name}. Run prepare.py first.")
        if args.pages and not args.check:
            record = OUTPUT / "records" / name
            record.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, record)
    if not args.check:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name, html in pages.items():
            (OUTPUT / name).write_text(html, encoding="utf-8")
            print("Wrote", (OUTPUT / name).relative_to(ROOT))
    print("36-map study: verified 17,280 map/evader/policy/seed totals and 72 reconstructed paths.")
    print("12-map benchmark: verified 1,560 map/policy/seed totals and four matched trajectories.")
