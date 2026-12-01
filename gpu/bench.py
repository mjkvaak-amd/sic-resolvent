"""Throughput of the kernel on the integrals of a sample, repeated to larger batches.

    python gpu/bench.py sample.pkl [devices, e.g. 0,1,2,3]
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

mp.dps = 2000        # mpmath rounds numbers to the current precision when it unpickles them
data = pickle.load(open(sys.argv[1], "rb"))
devices = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0]
mp.dps = data["digits"]
nl = qgpu.limbs_for()
base = qgpu.pack_items(data["pairs"], nl)
group = np.array(data["group"], dtype=np.int32)
cpu_rate = len(base) / data["seconds"]
print(f"{len(base)} integrals in the sample at {mp.dps} digits, {nl} limbs; reference {cpu_rate:.0f} integrals/s per core")
rng = np.random.default_rng(1)

lib = qgpu.Lib("cpu", nl)
t = time.perf_counter()
lib.logphi(base)
dt = time.perf_counter() - t
threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
print(f"same arithmetic on CPU, {threads} threads: {len(base) / dt:.0f} integrals/s = {len(base) / dt / threads:.0f} per thread")

pool = qgpu.GpuPool(devices[:1], nl)
for reps in (1, 8, 64):
    items = np.tile(base, reps)
    grp = np.concatenate([group + k * (int(group.max()) + 1) for k in range(reps)])
    perm = rng.permutation(len(items))
    items, grp = items[perm], grp[perm]
    for _ in range(2):
        t = time.perf_counter()
        pool.submit(0, items, grp)
        pool.result()
        wall = time.perf_counter() - t
    k0 = pool.kernel_seconds
    pool.submit(0, items, grp)
    pool.result()
    kern = pool.kernel_seconds - k0
    print(f"1 GPU, batch {len(items):8d}: kernel {kern:7.3f} s = {len(items) / kern:9.0f} integrals/s "
          f"= {len(items) / kern / cpu_rate:6.0f} reference cores; with transfer between processes {len(items) / wall:9.0f}/s")
pool.close()

if len(devices) > 1:
    pool = qgpu.GpuPool(devices, nl)
    reps, chunks = 16, 8 * len(devices)
    items = np.tile(base, reps)
    grp = np.concatenate([group + k * (int(group.max()) + 1) for k in range(reps)])
    for _ in range(2):
        t = time.perf_counter()
        for c in range(chunks):
            pool.submit(c, items, grp)
        for c in range(chunks):
            pool.result()
        wall = time.perf_counter() - t
    total = chunks * len(items)
    print(f"{len(devices)} GPUs, {chunks} batches of {len(items)}: {wall:.2f} s wall = {total / wall:.0f} integrals/s "
          f"= {total / wall / cpu_rate:.0f} reference cores")
    pool.close()
