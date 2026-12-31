"""Build the Cython evaluator against the existing CMake simulator libraries."""
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup

archives = ["build/imit/src/exact/libpm_exact.a", "build/imit/src/sim/libpm_sim.a"]
if not all(Path(a).is_file() for a in archives):
    raise SystemExit("From the code/ directory, first build the pm_oracle target in build/imit.")

# Use the same OpenMP link flags as the existing libraries, if enabled.
flags = []
for line in Path("build/imit/CMakeCache.txt").read_text().splitlines():
    if line.startswith("OpenMP_CXX_FLAGS:STRING=") and not line.endswith("NOTFOUND"):
        flags = line.split("=", 1)[1].split()

engine = Extension("_engine", ["python/pursuit/_engine.pyx"], language="c++",
                   include_dirs=["src"], extra_objects=archives, depends=archives,
                   extra_compile_args=["-std=c++20"], extra_link_args=flags)
setup(name="pursuit-engine",
      ext_modules=cythonize([engine], build_dir="build/cython", language_level=3),
      script_args=["build_ext", "--build-lib", "build/python", "--build-temp", "build/python_obj"])
