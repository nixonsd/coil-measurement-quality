"""Latency of one coil quality prediction: one row, one thread, as the sorting program calls it.

    python bench_coil_quality_model.py          # 20 000 calls

Budget: 2.7 ms per prediction (the sensor block gives a measurement every 2 cycles of 1.3 ms).
"""

import os
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import time

import numpy as np

import coil_quality_model as cq

BUDGET_MS = 2.7
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

here = os.path.dirname(os.path.abspath(__file__))
path = next(p for p in (os.path.join(here, "coil_quality.joblib"), os.path.join(here, "..", "models", "coil_quality.joblib"))
            if os.path.isfile(p))
assert cq.init_model(path)

rng = np.random.default_rng(42)
rows = rng.uniform(0, 1, (1000, 3))  # CoilEffectivness, UsedCoilArea, UsedObjArea
for r in rows[:500]:
    cq.predictQuality(*r)  # warm-up

t = np.empty(N)
for k in range(N):
    r = rows[k % len(rows)]
    t0 = time.perf_counter()
    cq.predictQuality(r[0], r[1], r[2])
    t[k] = time.perf_counter() - t0
t *= 1e3
print(f"{N} calls: median {np.median(t):.3f} ms, p99 {np.percentile(t, 99):.3f} ms, p99.9 {np.percentile(t, 99.9):.3f} ms, "
      f"max {t.max():.2f} ms; above {BUDGET_MS} ms: {(t > BUDGET_MS).sum()}")
