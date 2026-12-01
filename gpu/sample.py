"""Record the integrals behind some special values of a dimension, with reference results.

    python gpu/sample.py M DIGITS COUNT [--cache DIR]

Needs the group pickle of M in the cache (written by resolvent.py). Writes
cache/sample_M_DIGITS.pkl: {"digits", "pairs": [(y, b)], "group": [value index],
"ref": [log phi by qdl._log_phi], "pre": [value without the phi factors],
"values": [E], "seconds": CPU seconds of the reference}.
"""
import os
import pickle
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
M, DIGITS, COUNT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
CACHE = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else "cache"
sys.argv = ["resolvent.py", str(M), str(DIGITS)]

import __main__
import resolvent as R
import qdl
from mpmath import mp, mpc

__main__.Cls = R.Cls
mp.dps = DIGITS
elems, gens = pickle.load(open(os.path.join(CACHE, f"group_{M}.pkl"), "rb"))
random.seed(7)
chosen = random.sample(elems, min(COUNT, len(elems)))
lats = {}
pairs, group, ref = [], [], []
orig = qdl._log_phi
cur = [0]
spent = [0.0]


def hook(y, b):
    t = time.perf_counter()
    out = orig(y, b)
    spent[0] += time.perf_counter() - t
    pairs.append((y, b))
    group.append(cur[0])
    ref.append(out)
    return out


qdl._log_phi = hook
values = []
t0 = time.perf_counter()
for gi, (c, _) in enumerate(chosen):
    if c.latkey not in lats:
        lats[c.latkey] = qdl.Lattice(c.tau, R.one, R.eps3)
    cur[0] = gi
    values.append(lats[c.latkey].E(c.point(0, 1)))
total = time.perf_counter() - t0
# the same values with the phi factors left out
qdl._log_phi = lambda y, b: mpc(0)
pre = [lats[c.latkey].E(c.point(0, 1)) for c, _ in chosen]
out = {"digits": DIGITS, "pairs": pairs, "group": group, "ref": ref, "pre": pre, "values": values,
       "seconds": spent[0], "total": total}
path = os.path.join(CACHE, f"sample_{M}_{DIGITS}.pkl")
pickle.dump(out, open(path, "wb"))
print(f"{len(values)} values, {len(pairs)} integrals, {1e3 * spent[0] / len(pairs):.3f} ms per integral on one core, "
      f"{1e3 * total / len(values):.1f} ms per value -> {path}")
