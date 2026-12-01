"""The kernel against qdl._log_phi at several precisions, on the (y, b) of a sample.

    python gpu/bench_scale.py sample.pkl DIGITS[,DIGITS...] [device]

For each precision: time of qdl._log_phi on one core (a subset), time of the
kernel on one GPU (a batch), and the largest difference between the two.
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from mpmath import mp, mpf

import qdl
import qgpu

mp.dps = 2000        # mpmath rounds numbers to the current precision when it unpickles them
data = pickle.load(open(sys.argv[1], "rb"))
digits = [int(x) for x in sys.argv[2].split(",")]
device = int(sys.argv[3]) if len(sys.argv) > 3 else 0
pairs = data["pairs"]
step = max(1, len(pairs) // 4000)
pairs = pairs[::step][:4000]
for dps in digits:
    mp.dps = dps
    nl = qgpu.limbs_for()
    nref = max(40, min(400, int(40000 / dps)))
    t = time.perf_counter()
    ref = [qdl._log_phi(y, b) for y, b in pairs[:nref]]
    cpu = (time.perf_counter() - t) / nref
    t = time.perf_counter()
    qgpu.build("gpu", nl)
    tb = time.perf_counter() - t
    lib = qgpu.Lib("gpu", nl, device=device)
    base = qgpu.pack_items(pairs, nl)
    reps = 64                                   # 256,000 integrals: enough to fill the device
    items = np.tile(base, reps)
    lib.logphi(base)
    t = time.perf_counter()
    res = lib.logphi(items)
    gpu = (time.perf_counter() - t) / len(items)
    with mp.workprec(32 * nl):
        err = max(abs(lib.complex(r["re"], r["im"]) - want) / max(1, abs(want)) for r, want in zip(res[:nref], ref))
    ok = err < mpf(2) ** (2 - mp.prec) and int(res["lost"].max()) + 24 <= qgpu.GUARD
    print(f"{dps:5d} digits, {nl:3d} limbs: points {items['n'].mean():.0f}, poles {(items['k1'] + items['k2']).mean():.0f}; "
          f"CPU {1e3 * cpu:8.3f} ms/integral/core; GPU batch {len(items):7d}: {1 / gpu:9.0f} integrals/s "
          f"= {cpu / gpu:6.0f} cores; largest difference {mp.nstr(err, 2)} {'ok' if ok else 'FAIL'}; build {tb:.0f} s", flush=True)
    del lib
