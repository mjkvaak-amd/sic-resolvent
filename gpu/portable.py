"""The integral kernel built three ways (HIP, OpenMP target offload, CPU threads) on the same
integrals: are the results the same bits, and how fast is each.  One multiplication and one
sum per step for the cost of the arithmetic alone.

    python gpu/portable.py sample.pkl [kinds, e.g. gpu,omp,cpu] [device]
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from mpmath import mp

import qgpu

mp.dps = 2000
data = pickle.load(open(sys.argv[1], "rb"))
kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["gpu", "omp", "cpu"]
device = int(sys.argv[3]) if len(sys.argv) > 3 else 0
digits = [int(x) for x in os.environ.get("QG_DIGITS", str(data["digits"])).split(",")]
rng = np.random.default_rng(2)
for dps in digits:
    mp.dps = dps
    nl = qgpu.limbs_for()
    base = qgpu.pack_items(data["pairs"], nl)
    reps = max(1, 256000 // len(base))
    items = np.tile(base, reps)
    items = items[rng.permutation(len(items))]
    f = qgpu.dtypes(nl)[0]
    cnt = 1 << 20
    a = np.zeros(cnt, dtype=f)
    b = np.zeros(cnt, dtype=f)
    seed = [mp.mpf(1) / 3 + mp.mpf(k) / 977 for k in range(64)]
    one = np.zeros(64, dtype=f)
    qgpu.fill(one, seed, nl)
    a[:] = np.tile(one, cnt // 64)
    b[:] = np.tile(one[::-1], cnt // 64)
    ref = ref_ma = None
    for kind in kinds:
        t = time.perf_counter()
        try:
            lib = qgpu.Lib(kind, nl, device=device)
        except Exception as err:
            print(f"{dps} digits, {kind}: build or start failed: {err!r}", flush=True)
            continue
        t_build = time.perf_counter() - t
        n_items = items if kind != "cpu" else items[:len(base) * min(reps, 4)]
        lib.logphi(n_items[:1024])
        t = time.perf_counter()
        res = lib.logphi(n_items)
        dt = time.perf_counter() - t
        same = ""
        if ref is None:
            ref = res
        else:
            k = min(len(ref), len(res))
            same = ("  same bits as the first" if ref[:k].tobytes() == res[:k].tobytes()
                    else "  DIFFERENT from the first")
        steps = 2000 if kind != "cpu" else 20       # long enough to stand out from the copies
        lib.muladd(a[:4096], b[:4096], 2)
        out, dm = lib.muladd(a, b, steps)
        out2, dm2 = lib.muladd(a, b, 2 * steps)
        rate = cnt * steps / (dm2 - dm)
        short = lib.muladd(a[:4096], b[:4096], 20)[0].tobytes()
        if ref_ma is None:
            ref_ma = short
        same_ma = "same bits" if short == ref_ma else "DIFFERENT bits"
        print(f"{dps} digits, {nl} limbs, {kind}: build+start {t_build:.0f} s; {len(n_items)} integrals in {dt:.3f} s"
              f" = {len(n_items) / dt:,.0f}/s{same}; multiply-add {rate:,.0f}/s ({dm:.2f} s, {dm2:.2f} s; {same_ma})",
              flush=True)
