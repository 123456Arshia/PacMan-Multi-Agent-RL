# Cloud environment: readiness report

> **Historical document, November 2026.** This describes the cloud machine used for the first experiments. The scripts and folders `scripts/check_env.sh`, `scripts/check_ui.sh`, `env_check/` and `ui/` are not included here. The [overview](../README.md) and the [tour of the C++ code](CPP.md) describe the finished project.

Verified 2026-11-08 in the `dqn` cloud environment. Everything below was run, not assumed.
**Environment problems and application problems are listed separately on purpose.**

## 1. What is configured

| Item | Setting |
|---|---|
| Cloud environment | `dqn` (personal), attached to this repository |
| Extra network host | `download.pytorch.org` (package registries such as PyPI and apt are allowed by default) |
| LibTorch | CPU-only 2.15.0, installed to `/opt/libtorch` by the environment's setup script (SHA-256 checked) |
| Environment variable | `CMAKE_PREFIX_PATH=/opt/libtorch` |
| Qt | Qt 6.4.2 Widgets (`qt6-base-dev`) installed by the same setup script, tested by removing it and re-running the script |
| Toolchain (preinstalled) | g++ 13.3, clang 18, CMake 3.28, Ninja, make, gdb, valgrind, clang-format, clang-tidy |
| C++ standard | **C++20.** LibTorch 2.15 refuses to compile below it (`#error C++20 or later compatible compiler is required`), and its CMake config forces `cxx_std_20`. The README's "C++17" is outdated for this LibTorch. |
| Repository scaffolding | `env_check/`, `scripts/check_env.sh`, `.clang-format`, `.gitignore`, `configs/`, `checkpoints/`, `results/` |

Why the CPU wheel and not `pip install torch`: PyPI's x86-64 wheel is the CUDA build. Even `libtorch_cpu.so`
links `libcudart`/`libcupti`, so it cannot load without several GB of CUDA libraries. The CPU wheel is fetched
by direct URL because the package index's own links point at a second host (`download-r2.pytorch.org`) that is not allowed.

## 2. Verified by compiling and running

* Smoke test (independent of the application): matmul vs naive loops, autograd, a 4-30-4 MLP trained with Adam
  (held-out MSE 0.334 to 0.0006), config file and results CSV round-trip, model + Adam checkpoint save/load
  (bit-exact), and resuming from a checkpoint reproduces an uninterrupted run exactly.
* Same checks under AddressSanitizer + UndefinedBehaviorSanitizer: no reports.
* `clang-format` clean on the new files; `clang-tidy` (bugprone, performance, analyzer) runs and is clean.
* Git: `git push --dry-run` to `origin` succeeded; the scaffolding was pushed on `claude/zealous-gates-if4blk`.

## 3. Reproduce

```bash
scripts/check_env.sh                 # build + smoke test + prototype probe (~40 s)
BENCH=1 scripts/check_env.sh         # also prints training throughput
SANITIZE=1 scripts/check_env.sh      # ASan + UBSan build
clang-format --dry-run -Werror env_check/*.cpp
clang-tidy -p build/env_check --header-filter='^/home/user/Dqn/.*' env_check/smoke_test.cpp
```

Exit status of `check_env.sh` covers environment checks only. The application section is informational.

## 4. Resources

| | |
|---|---|
| CPU | 4 vCPU, Intel Xeon 2.3 GHz, AVX2 / AVX-512 |
| Memory | 15 GiB, no cgroup limit visible |
| Disk | about 29 GB free |
| GPU | none (no `nvidia-smi`, no `/dev/nvidia*`, no `/dev/dri`) |

Measured on this machine (one DQN-style learn step = forward + backward + Adam):

| Network | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| 4-30-4, batch 100 (prototype size) | 11,005 steps/s | 10,693 | 10,344 |
| 64-128-5, batch 128 (plausible ghost size) | 5,920 steps/s | 5,398 | 5,344 |

Extra intra-op threads do not help networks this small. Use one thread per process
(`torch::set_num_threads(1)`) and use the four cores by running several processes or environments in parallel.

## 5. Graphical applications

The UI toolkit is **Qt 6** (Widgets, Ubuntu's Qt 6.4.2, installed by the setup script). There is no physical display,
no GPU and no OpenGL acceleration, so everything is software-rendered.

Verified with Qt (`scripts/check_ui.sh`, `ui/torch_qt_probe.cpp`):

* Qt and LibTorch work in one process and one translation unit when Qt is built with `QT_NO_KEYWORDS`
  (a LibTorch network's output was read and a Qt widget was rendered and grabbed offscreen).
* Qt's `offscreen` and `xcb` platform plugins are installed, so `QT_QPA_PLATFORM=offscreen` needs no display server.

Verified earlier with SDL2 (a test pattern, not game output): a real X11 window under `xvfb-run` can be screenshotted
with ImageMagick `import -window root`, so a windowed Qt run under Xvfb is expected to work the same way (**not yet tried with Qt**).

**Not yet verified:** building and running the vendored upstream game (`third_party/qt-pac-man`). The sandbox's
permission check refused to build and run code from an external repository without the user's go-ahead; it has been
read for risky behaviour instead (no process execution, networking, dynamic loading, environment access or file writes;
its only file access is reading the maze from a Qt resource). `scripts/check_ui.sh` does the build and run once allowed.

Consequences for the project: the UI can be developed and tested here, a frame or screenshot can be produced on demand,
and `ffmpeg` is installed for turning frame sequences into video. Live interaction (mouse and keyboard) is not available
from the cloud; the same binary runs interactively on a local machine with a real display.
Not tested: streaming a live display (VNC/noVNC) out of the container, or serving a web UI to a browser.

## 6. Persisting checkpoints, configs and results

The container is ephemeral; only what is pushed to GitHub survives. A DQN checkpoint here is tiny
(model 5 KB, optimizer state 13 KB), so curated artifacts are committed:

* `configs/` run configurations (one file per experiment)
* `checkpoints/` selected models (model and optimizer state, so training can resume)
* `results/` metrics CSV/JSON and evaluation summaries
* Scratch output goes in `scratch/` or `build/`, which are git-ignored.

`git-lfs` is installed if checkpoints ever grow large; LFS access through the proxy has not been tested.

## 7. Remaining blockers

**Environment: none for development and short experiments.** Not yet proven:

* The setup script has been run by hand in this container, not yet by a fresh container build.
  The first new session on `dqn` is the real test; if `/opt/libtorch` is missing there, re-run the script.
* No GPU: fine for this problem size, but any later large-network experiment would be CPU-bound.

**Application (existing prototype `dq 2.cpp`):** compiles and links, but is not yet a runnable application
and its training loop crashes. See `docs/DESIGN.md` for the full list and the plan.
