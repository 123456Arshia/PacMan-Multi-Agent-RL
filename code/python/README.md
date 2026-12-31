# Python pursuit experiments

[Run guide](../../GUIDE.md) · [Results](../../results/README.md) · [Benchmark table](../../results/benchmark.csv)

The Python learning code uses a C++ simulator and an exact solver through Cython. The matched-control study draws on the earlier distributional critics and the frozen imitation teachers from Phase 2.

| Component | Implementation |
| --- | --- |
| Joint-move graph network | [gnn.py](pursuit/gnn.py), [policy.py](pursuit/policy.py) |
| Imitation and training examples | [train.py](pursuit/train.py), [data.py](pursuit/data.py) |
| Double DQN and QR-DQN | [rl.py](pursuit/rl.py), [rl_train.py](pursuit/rl_train.py) |
| Flow-matching critic | [model.py](flow_study/model.py) |
| Hybrid and finite-horizon critic | [hybrid model](hybrid_study/model.py), [horizon model](horizon_study/model.py) |
| Matched controls | [learner.py](controls_study/learner.py), [fleet.py](controls_study/fleet.py), [evaluate.py](controls_study/evaluate.py) |

## Reproduce on a fresh machine

Use Python 3.11, CMake 3.22+, Ninja and a C++20 compiler. The [requirements file](requirements.txt) specifies the Python dependencies. Start in the repository root.

```bash
cd code
python3.11 prepare.py
python3.11 -m venv build/graph_env
source build/graph_env/bin/activate
python -m pip install -r python/requirements.txt
cmake -S . -B build/imit -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_DISABLE_FIND_PACKAGE_Torch=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON
cmake --build build/imit --target pm_oracle pm_starts --parallel 2
python python/build_engine.py
python python/build_arena.py
export PYTHONPATH=build/python:python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s python -p 'test_*.py'
```

In a fresh shell, return to `code/`, reactivate the virtual environment and repeat the exports. Set up the appropriate CUDA PyTorch environment when training on a GPU, then follow the [matched-control instructions](../../GUIDE.md#run-a-new-study).

The [decision notebook](../demo/teacher_decisions.ipynb) uses the saved weights on a CPU. The [guide](../../GUIDE.md#verify-the-earlier-benchmark) also covers restoring the earlier forecasts and verifying the training inputs and per-map records.
