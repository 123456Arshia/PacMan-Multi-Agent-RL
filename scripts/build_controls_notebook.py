#!/usr/bin/env python3
"""Write notebooks/Pursuit-Controls.ipynb with its sources and inputs embedded.

The notebook needs no repository, Drive or upload. Run without arguments after changing
any embedded file, or with --check to compare the committed notebook with the sources.
Uses only the standard library.
"""
import argparse
import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/Pursuit-Controls.ipynb"
PATTERNS = (
    "CMakeLists.txt", "configs/p5_*.txt", "maps/**/*.txt", "maps/**/*.csv", "maps/**/*.tsv",
    "maps/**/SHA256SUMS", "src/app/*", "src/exact/*", "src/sim/*",
    "python/build_*.py", "python/test_fleet.py", "python/test_controls.py", "python/controls_study/*",
    "python/flow_study/*", "python/horizon_study/*", "python/hybrid_study/*", "python/pursuit/*",
    "results/controls/PROTOCOL.md", "results/controls/DEVIATIONS.md", "results/flow/PROTOCOL.md", "results/horizon/PROTOCOL.md",
    "results/hybrid/PROTOCOL.md", "results/imit/episodes/refs.val.csv", "results/phase2/PROTOCOL.md",
    "results/phase2/*.json", "results/phase2/models/gnn_il_s*.pt", "results/phase2/train/gnn_il_s*.csv",
    # test_fleet.py replays one seed of the archived models.
    "results/horizon/run.json", "results/horizon/models/*_s0.pt", "results/horizon/train/*_s0.csv",
    "results/horizon/starts/phase2-*-seed0-batch0-block0.txt",
    "scripts/controls_maps.py", "scripts/gen_maps.py", "scripts/horizon_maps.py", "scripts/hybrid_maps.py",
    "scripts/phase2_maps.py",
)


def sources():
    return {f for pattern in PATTERNS for f in ROOT.glob(pattern)
            if f.is_file() and "__pycache__" not in f.parts and f.name != ".DS_Store"}


def archive():
    files = sources()
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(files):
            info = zipfile.ZipInfo(f.relative_to(ROOT).as_posix(), (1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, f.read_bytes())
    return data.getvalue(), len(files)


INTRO = """# Matched controls for the pursuit study

**10 seeds × 14 training setups = 140 models, trained and tested on one Colab GPU**

This notebook answers four questions about the published results.

1. Do the teacher penalty and five-step targets also help QR-DQN and flow matching?
2. Does four times more training change the ranking?
3. Does reinforcement learning beat the frozen teacher it starts from?
4. Do the rankings hold on 36 new maps and against other evaders?

### How to run it

1. **Runtime → Change runtime type → GPU.** An L4 is a good choice. A T4 works with **High-RAM** on. An A100 is not needed.
2. **Runtime → Run all.**
3. Keep this tab open. When it finishes, your browser downloads `Pursuit-Controls-results.zip`. Allow the download if asked.

All code, maps and teachers are embedded. Nothing is uploaded, and Google Drive is used only if you tick the box below. If a step stops, run the notebook again on the same machine and it continues from the last finished part.
"""

SETUP = r'''#@title 1. Check the GPU { display-mode: "form" }
#@markdown Tick to keep a copy in your Google Drive, so a lost session can be continued. Colab will ask for permission.
SAVE_TO_DRIVE = False  #@param {type:"boolean"}

import base64, hashlib, io, json, os, platform, shutil, subprocess, sys, threading, time, zipfile
from pathlib import Path

# DEVICE and ROOT_DIR can be set to test this notebook outside Colab.
DEVICE = os.environ.get("CONTROLS_DEVICE", "cuda")
BASE = Path(os.environ.get("CONTROLS_ROOT", "/content"))
TRIAL = os.environ.get("CONTROLS_TRIAL") == "1"
import torch
if DEVICE == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. Choose Runtime > Change runtime type > GPU, then Run all.")
    assert (torch.eye(4, device="cuda") @ torch.ones(4, device="cuda")).sum().item() == 4
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU: {torch.cuda.get_device_name(0)}, {memory:.0f} GB")
    if memory < 14:
        raise RuntimeError("This GPU has too little memory. Choose an L4, T4 or A100.")
THREADS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
quota = Path("/sys/fs/cgroup/cpu.max")
if quota.exists() and not quota.read_text().startswith("max"):
    limit, period = map(int, quota.read_text().split())
    THREADS = max(1, min(THREADS, limit // period))
print(f"{THREADS} CPU threads for the simulator, Python {platform.python_version()}, PyTorch {torch.__version__}")
if THREADS < 4:
    print("Few CPU threads. Turning on High-RAM under Change runtime type makes this notebook faster.")
'''

RESTORE = r'''#@title 3. Unpack and verify the sources { display-mode: "form" }
DIGEST = "@DIGEST@"
archive = base64.b64decode("".join(SOURCE))
assert hashlib.sha256(archive).hexdigest() == DIGEST, "The embedded archive is damaged. Upload the notebook again."
root = BASE / f"pursuit-controls-{DIGEST[:12]}"
with zipfile.ZipFile(io.BytesIO(archive)) as z:
    assert all(root.resolve() in (root / n).resolve().parents for n in z.namelist())
    z.extractall(root)
out = root / "runs/controls"
out.mkdir(parents=True, exist_ok=True)
(root / "logs").mkdir(exist_ok=True)
env = dict(os.environ, PYTHONPATH=f"{root}/build/python:{root}/python", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           CUBLAS_WORKSPACE_CONFIG=":4096:8", FLEET_DEVICE=DEVICE)
py = sys.executable


def run(name, *cmd, show=True):
    """Run one step, print its output as it appears and keep a log."""
    begin, tail = time.monotonic(), []
    with (root / "logs" / f"{name}.log").open("a") as log:
        proc = subprocess.Popen([str(c) for c in cmd], cwd=root, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                tail = tail[-60:] + [line]
                if show:
                    print(line, end="", flush=True)
        except BaseException:
            proc.terminate()
            raise
    if proc.wait():
        if not show:
            print("".join(tail))
        raise RuntimeError(f"Step '{name}' failed. The lines above show why.")
    print(f"{name}: done in {(time.monotonic()-begin)/60:.1f} min", flush=True)


def copy_new(source, target):
    for f in source.rglob("*"):
        # Unfinished files end in .tmp or .tmp.npz.
        if f.is_file() and ".tmp" not in f.name and "starts" not in f.relative_to(source).parts:
            to = target / f.relative_to(source)
            if not to.exists() or to.stat().st_size != f.stat().st_size:
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, to.with_name(to.name + ".part"))
                to.with_name(to.name + ".part").replace(to)


saved = None
if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    saved = Path("/content/drive/MyDrive") / root.name
    saved.mkdir(exist_ok=True)
    copy_new(saved, out)

    def keep_saving():
        while True:
            time.sleep(60)
            try:
                copy_new(out, saved)
            except OSError as error:
                print("Drive copy will be retried:", error)
    threading.Thread(target=keep_saving, daemon=True).start()
    print("Saving to", saved)
print("Verified sources", DIGEST[:12], "in", root)
'''

BUILD = r'''#@title 4. Build the C++ simulator and test it { display-mode: "form" }
import importlib.util
if importlib.util.find_spec("Cython") is None:
    run("cython", py, "-m", "pip", "install", "-q", "Cython>=3,<4", show=False)
run("cmake", "cmake", "-S", ".", "-B", "build/imit", "-DCMAKE_BUILD_TYPE=Release",
    "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON",
    "-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON", show=False)
run("simulator", "cmake", "--build", "build/imit", "--target", "pm_oracle", "pm_starts",
    "--parallel", THREADS, show=False)
run("engine", py, "python/build_engine.py", show=False)
run("fleet", py, "python/build_arena.py", *(["--native"] if platform.system() == "Linux" else []), show=False)
run("maps", py, "-B", "scripts/controls_maps.py", "--check")
# The stacked GPU trainer must agree with the original one-model trainer on this machine.
run("tests", py, "-m", "unittest", "-v", "python/test_fleet.py")
'''

TRAIN = r'''#@title 5. Train and freeze 140 models { display-mode: "form" }
run("train", py, "-m", "controls_study.fleet", "--mode", "smoke" if TRIAL else "train",
    "--device", DEVICE, "--threads", THREADS)
if TRIAL:
    raise SystemExit("Trial run stops here.")
info = json.loads((out / "run.json").read_text())
models = len(list((out / "models").glob("*.pt")))
assert models == 140 and (out / "frozen.json").exists()
print(f"{models} models trained on {info['accelerator']} and frozen before any test map was played.")
'''

TEST = r'''#@title 6. Play the test maps { display-mode: "form" }
run("evaluate", py, "-m", "controls_study.fleet", "--mode", "evaluate", "--suite", "controls",
    "--device", DEVICE, "--threads", THREADS)
'''

TABLE = r'''#@title 7. First look at the results { display-mode: "form" }
import numpy as np
from IPython.display import Markdown, display
LABELS = {"hybrid": "Hybrid", "qr": "QR-DQN", "flow": "Flow matching"}
CHANGES = {"": "nothing added", "_n5": "five-step targets", "_kl": "teacher penalty", "_n5_kl": "both",
           "_fast": "fast target refresh", "_n5_fast": "five steps + fast refresh"}


def rates(evader):
    """Capture rate on the 36 new maps, as [map, seed] per controller and budget."""
    cells, script = {}, []
    for f in sorted((out / "eval").glob(f"controls-controls_*-{evader}.npz")):
        with np.load(f) as z:
            script.append(z["g4"].mean())
            for name, won in zip(z["models"], z["captured"]):
                cells.setdefault(str(name).rsplit("/", 1)[0], []).append(won.mean())
    assert len(script) == 36
    return {k: 100*np.array(v).reshape(36, 10) for k, v in cells.items()}, 100*np.mean(script)


def cell(r):
    return f"{r.mean():.1f} ± {r.mean(0).std(ddof=1):.1f}"


p5, g4 = rates("P5")
weak, g4_weak = rates("P5eta0.1")
rows = ["| Controller | Added in training | Published budget | 4× budget | 4× budget, P5 errs 10% |", "|---|---|--:|--:|--:|",
        f"| **Frozen teacher** | no RL | **{cell(p5['teacher/greedy/0'])}** | | {cell(weak['teacher/greedy/0'])} |"]
for critic, label in LABELS.items():
    for change, text in CHANGES.items():
        if f"controls/{critic}{change}/48" in p5:
            a = f"controls/{critic}{change}"
            rows.append(f"| {label} | {text} | {cell(p5[a+'/48'])} | {cell(p5[a+'/192'])} | {cell(weak[a+'/192'])} |")
rows.append(f"| Scripted G4 | | {g4:.1f} | | {g4_weak:.1f} |")
display(Markdown("**Capture rate (%) on 36 new maps**, mean ± SD over ten training seeds\n\n" + "\n".join(rows)))
'''

SAVE = r'''#@title 8. Download the results { display-mode: "form" }
target = BASE / "Pursuit-Controls-results.zip"
files = sorted(f for part in ("models", "train", "curves", "eval") for f in (out / part).iterdir() if ".tmp" not in f.name)
files += [out / "run.json", out / "frozen.json"]
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, "controls/" + f.relative_to(out).as_posix())
    for f in sorted((root / "logs").glob("*.log")):
        z.write(f, "controls/logs/" + f.name)
    z.writestr("controls/SHA256SUMS", "".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}\n" for f in files))
if saved:
    shutil.copyfile(target, saved / target.name)
print(f"{target.name}: {target.stat().st_size/2**20:.0f} MB, {len(files)} files")
print("SHA-256", hashlib.sha256(target.read_bytes()).hexdigest())
if DEVICE == "cuda":
    from google.colab import files as browser
    browser.download(str(target))
'''


def notebook(data):
    text = base64.b64encode(data).decode()
    # One string per line keeps the file readable by tools that dislike very long lines.
    lines = [text[i:i+4000] for i in range(0, len(text), 4000)]
    embedded = ('#@title 2. Embedded code, maps and teachers { display-mode: "form" }\nSOURCE = [\n'
                + "".join(f'    "{s}",\n' for s in lines) + "]\nprint(f\"{len(''.join(SOURCE))/2**20:.1f} MB embedded\")\n")
    cells = [("markdown", INTRO), ("code", SETUP), ("code", embedded),
             ("code", RESTORE.replace("@DIGEST@", hashlib.sha256(data).hexdigest())),
             ("code", BUILD), ("code", TRAIN), ("code", TEST), ("code", TABLE), ("code", SAVE)]
    out = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        accelerator="GPU", colab=dict(name=DEST.name, gpuType="L4", machine_shape="hm"),
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python")), cells=[])
    for i, (kind, source) in enumerate(cells):
        cell = dict(cell_type=kind, id=f"controls{i:02d}", metadata={}, source=source.strip("\n").splitlines(True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[], metadata=dict(cellView="form"))
        out["cells"].append(cell)
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.check:
        # Compare embedded files, not compressed bytes, which depend on the zlib version.
        text = DEST.read_text(encoding="utf-8")
        embedded = "".join(json.loads(text)["cells"][2]["source"])
        data = base64.b64decode("".join(re.findall(r'^    "([A-Za-z0-9+/=]+)",$', embedded, re.M)))
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            held = {n: z.read(n) for n in z.namelist()}
        if held != {f.relative_to(ROOT).as_posix(): f.read_bytes() for f in sources()} or notebook(data) != text:
            raise SystemExit("Stale notebook, run python3 scripts/build_controls_notebook.py")
        count = len(held)
    else:
        data, count = archive()
        text = notebook(data)
        DEST.write_text(text, encoding="utf-8")
    print(f"{'Verified' if args.check else 'Wrote'} {DEST.relative_to(ROOT)}, {len(text)/2**20:.1f} MB, {count} embedded files")


if __name__ == "__main__":
    main()
