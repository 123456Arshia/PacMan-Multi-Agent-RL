"""Build the compiled parts of controls_study.

Run after the CMake targets in python/README.md, from the repository root. Compiles
_arena.pyx (one map, any evader), _encode.pyx (features) and _fleet.pyx (many maps and
models at once, used by the GPU runner) into build/python next to _engine. Any Cython 3
works. Pass --cython to use an interpreter that has it installed.
"""
import argparse
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBS = ("build/imit/src/exact/libpm_exact.a", "build/imit/src/sim/libpm_sim.a")
MODULES = {"_arena": LIBS, "_encode": (), "_fleet": LIBS}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cython", default=sys.executable, help="Python interpreter with Cython 3")
    cli.add_argument("--cxx", default="c++")
    cli.add_argument("--native", action="store_true", help="Optimize for this machine's CPU")
    cli.add_argument("--out", default="build/python", help="Folder for the compiled modules")
    args = cli.parse_args()
    if not all((ROOT/a).is_file() for a in LIBS):
        cli.exit(1, "First build the pm_oracle target in build/imit.\n")
    for part in ("build/cython", args.out):
        (ROOT/part).mkdir(parents=True, exist_ok=True)
    shared = (["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin"
              else ["-shared", "-pthread"])
    # No contraction, so every machine rounds the features and potentials alike.
    flags = ["-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-ffp-contract=off",
             *(["-march=native"] if args.native else [])]

    def build(name):
        source = f"build/cython/{name}.cpp"
        subprocess.run([args.cython, "-m", "cython", "--cplus", "-3",
                        f"python/controls_study/{name}.pyx", "-o", source], cwd=ROOT, check=True)
        target = f"{args.out}/{name}" + sysconfig.get_config_var("EXT_SUFFIX")
        subprocess.run([args.cxx, *flags, *shared, "-Isrc", "-Ipython/controls_study",
                        "-I" + sysconfig.get_paths()["include"], source, *MODULES[name], "-o", target],
                       cwd=ROOT, check=True)
        return target

    with ThreadPoolExecutor(len(MODULES)) as pool:
        for target in pool.map(build, MODULES):
            print("Built", target)


if __name__ == "__main__":
    main()
