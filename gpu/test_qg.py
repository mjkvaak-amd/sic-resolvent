"""Tests of the multi-precision kernel against mpmath and against qdl._log_phi.

    python gpu/test_qg.py cpu|gpu [sample.pkl]

1. every operation of mpgpu.h on random inputs, against mpmath at higher precision;
2. the integrals of a sample (gpu/sample.py), against the results of qdl._log_phi,
   and the special values rebuilt from the sums.
"""
import os
import pickle
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from mpmath import mp, mpf, mpc
import mpmath

import qgpu

kind = sys.argv[1]
sample = sys.argv[2] if len(sys.argv) > 2 else None
mp.dps = 2000        # mpmath rounds numbers to the current precision when it unpickles them
data = pickle.load(open(sample, "rb")) if sample else None
mp.dps = data["digits"] if data else 125
lib = qgpu.Lib(kind)
nl = lib.nl
bits = 32 * nl
print(f"library {kind}, {nl} limbs ({bits} bits), mp.prec {mp.prec}, devices {lib.devices}, "
      f"series terms {int(lib.c['texp'][0])}/{int(lib.c['tsin'][0])}, Newton steps {int(lib.c['ninv'][0])}")

random.seed(3)


def rnd(lo, hi):
    """Random number of full length with exponent in [lo, hi)."""
    v = mpf(random.getrandbits(bits) | (1 << (bits - 1))) / mpf(2) ** bits
    return v * mpf(2) ** random.randrange(lo, hi) * random.choice((1, -1))


def worst(got, want, absolute=False):
    """Largest relative (or absolute) error, in units of 2^-bits."""
    w = mpf(0)
    for g, x in zip(got, want):
        g = lib.value(g)
        w = max(w, abs(g - x) / (abs(x) if x and not absolute else 1))
    return float(w * mpf(2) ** bits)


N = 2000
ok = True
with mp.workprec(bits + 200):
    a = [rnd(-40, 40) for _ in range(N)]
    b = [rnd(-40, 40) for _ in range(N)]
    near = [x * (1 + mpf(2) ** -random.randrange(1, bits - 2)) for x in a]       # for cancellation
    near = [qgpu.from_rec(r, nl) for r in lib.op(1, near, [0] * N)]              # as the library reads them
    small = [rnd(-30, 11) for _ in range(N)]                                      # arguments of exp, sin, cos
    ints = [mpf(random.randrange(-2 ** 31 + 1, 2 ** 31)) for _ in range(N)]
    cases = [
        ("mul", 0, a, b, [x * y for x, y in zip(a, b)], 8),
        ("add", 1, a, b, [x + y for x, y in zip(a, b)], 8),
        ("sub", 2, a, b, [x - y for x, y in zip(a, b)], 8),
        ("sub, nearby", 2, a, near, [x - y for x, y in zip(a, near)], 8),
        ("inverse", 3, a, b, [1 / x for x in a], 64),
        ("exp", 4, small, b, [mpmath.exp(x) for x in small], 2 ** 22),
        ("sin (abs)", 5, small, b, [mpmath.sin(x) for x in small], 2 ** 16),
        ("cos (abs)", 6, small, b, [mpmath.cos(x) for x in small], 2 ** 16),
        ("times integer", 7, a, ints, [x * y for x, y in zip(a, ints)], 8),
    ]
    for name, op, x, y, want, limit in cases:
        w = worst(lib.op(op, x, y), want, "abs" in name)
        good = w <= limit
        ok &= good
        print(f"  {name:14s} worst error {w:10.3g} units in the last place (limit {limit}) {'ok' if good else 'FAIL'}")

if data:
    import qdl
    pairs, ref = data["pairs"], data["ref"]
    t0 = time.perf_counter()
    items = qgpu.pack_items(pairs, nl)
    t1 = time.perf_counter()
    res = lib.logphi(items)
    t2 = time.perf_counter()
    res = lib.logphi(items)
    t3 = time.perf_counter()
    lost = int(res["lost"].max())
    err = mpf(0)
    with mp.workprec(bits):
        for r, want in zip(res, ref):                 # the reference is rounded to mp.prec
            err = max(err, abs(lib.complex(r["re"], r["im"]) - want) / max(1, abs(want)))
    print(f"  {len(pairs)} integrals: packing {1e6 * (t1 - t0) / len(pairs):.1f} us each; "
          f"first call {t2 - t1:.3f} s, second {t3 - t2:.3f} s = {len(pairs) / (t3 - t2):.0f} integrals/s "
          f"(reference: {len(pairs) / data['seconds']:.0f}/s on one core)")
    print(f"  points n {items['n'].min()}..{items['n'].max()} (mean {items['n'].mean():.0f}), "
          f"poles {(items['k1'] + items['k2']).min()}..{(items['k1'] + items['k2']).max()} "
          f"(mean {(items['k1'] + items['k2']).mean():.0f})")
    tol = mpf(2) ** (2 - mp.prec)
    good = err < tol and lost + 24 <= qgpu.GUARD
    ok &= good
    print(f"  largest relative difference from qdl._log_phi {float(err):.2e} (limit {float(tol):.0e}), "
          f"bits lost to small sines at most {lost} {'ok' if good else 'FAIL'}")
    # the special values from the sums
    group = np.array(data["group"], dtype=np.int32)
    sre, sim, wl = lib.sums(res, group, len(data["values"]))
    verr = mpf(0)
    for g, (pre, want) in enumerate(zip(data["pre"], data["values"])):
        got = pre * mpmath.exp(lib.complex(sre[g], sim[g]))
        verr = max(verr, abs(got - want) / abs(want))
    good = verr < mpf(10) ** (-mp.dps + 4)
    ok &= good
    print(f"  {len(data['values'])} special values rebuilt: largest relative difference {float(verr):.2e} {'ok' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
