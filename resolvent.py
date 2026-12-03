"""Weyl-Heisenberg SIC fiducial in dimension M from real special values of
Faddeev's quantum dilogarithm, through Lagrange resolvents (see METHOD.md).

K = Q(sqrt((M+1)(M-3))). The Galois group C of the ray class field over K is
abelian and acts on the special values through the lattice (reciprocity law:
Radchenko-Wheeler, "Stark units for real quadratic fields and reciprocity
laws", 4 Oct 2026, Cor. 1). For y in the field and a character chi of C put

    rho_chi(y) = sum_b conj(chi(b)) sigma_b(y).

Products rho_chi1 ... rho_chir with chi1...chir = 1 are C-invariant, so they
lie in O_K (x) Z[zeta_m]; with r <= 3 they are sums of at most n^3 terms of
bounded size at every place. Their coordinates in O_K are therefore small and
are recognised exactly from low-precision values; swapping sqrt(D) gives the
same products at the other real place of K, and the values tau(sigma_b(y))
(the SIC overlaps) follow by solving for the resolvents and inverting the
Fourier transform on C.

Usage: python resolvent.py M [digits|auto] [max_index] [--workers N] [--cache DIR]
                           [--gpus LIST] [--cpu-algebra] [--heavy N] [--estimate]

Writes out/sic_M.json (fiducial vector and run statistics); exit code 0 if the
result satisfies the SIC equations to half the working digits.

digits        working precision in decimal digits (default: chosen from M)
max_index     largest norm of the prime ideals used as generators (default 2000)
--workers N   special values, class products, keys, label orbits in N processes
--gpus LIST   the integrals of the special values on these GPUs (gpu/qgpu.py), e.g.
              0,1,2,3: the worker processes prepare them, one process per GPU
              evaluates them; and the transforms, products, rounding and solving
              of every label orbit on the first of them (gpu/qalg.py)
              Without --gpus everything runs on the CPU, and no GPU, driver or
              compiler is needed. QG_KIND=omp builds the kernels for OpenMP target
              offload instead of HIP, QG_KIND=cpu for CPU threads (no GPU).
--cpu-algebra with --gpus: only the integrals on the GPUs
--cache DIR   keep the group, the keys and the special values in DIR and reuse
              them: a stopped run continues where it was
--heavy N     without --gpus: at most N processes at once for the label orbits (each
              holds several lists of one number per class; default: as --workers)
--estimate    stop after the special values with the number of digits the
              rounding will need (a cheap first pass at low precision)
"""
import gc
import json
import os
from collections import deque
import pickle
import sys
import time
from fractions import Fraction as Fr
from math import gcd, lcm, isqrt, log10, ceil, prod
from operator import mul

import gmpy2
import numpy as np
from mpmath import mp, mpf, mpc, exp, pi, sqrt, eye, mnorm, nint, root

from qdl import QF, Lattice, coords, reduce_basis, _to_mpfr, _from_mpfr
from okround import recognise, conj_val, squarefree, NeedDigits

_argv = sys.argv[1:]
WORKERS, CACHE, GPUS = 1, None, []
if "--gpus" in _argv:
    _i = _argv.index("--gpus")
    GPUS = [int(x) for x in _argv[_i + 1].split(",")]
    del _argv[_i:_i + 2]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu"))
    import qgpu
    qgpu.check_compiler()                 # the only place where a GPU or a compiler is needed
if "--workers" in _argv:
    _i = _argv.index("--workers")
    WORKERS = int(_argv[_i + 1])
    del _argv[_i:_i + 2]
HEAVY = None                              # processes at once for the label-orbit stage
if "--heavy" in _argv:
    _i = _argv.index("--heavy")
    HEAVY = int(_argv[_i + 1])
    del _argv[_i:_i + 2]
DEVICE_ALGEBRA = bool(GPUS) and "--cpu-algebra" not in _argv     # the base orbit on the first device
if "--cpu-algebra" in _argv:
    _argv.remove("--cpu-algebra")
TEST_LEFT = int(os.environ.get("QG_TEST_LEFT", "0"))             # see device_layers
ESTIMATE = "--estimate" in _argv          # stop after the estimate of the digits needed
if ESTIMATE:
    _argv.remove("--estimate")
if "--cache" in _argv:
    _i = _argv.index("--cache")
    CACHE = _argv[_i + 1]
    del _argv[_i:_i + 2]
    os.makedirs(CACHE, exist_ok=True)
M = int(_argv[0]) if len(_argv) > 0 else 5
DIGITS = int(_argv[1]) if len(_argv) > 1 and _argv[1] != "auto" else None
MAXIDX = int(_argv[2]) if len(_argv) > 2 else 2000
assert M >= 4
mp.dps = DIGITS or 30

D = (M + 1) * (M - 3)
eps = QF(M - 1, 1, D) / 2
eps3 = eps * eps * eps
one = QF(1, 0, D)
D0, _f = squarefree(D)
FCOND = _f if D0 % 4 == 1 else _f // 2
STATS = {"E": 0, "rec": 0, "maxdigits": 0, "orbits": 0, "zeros": 0}


def tol():
    return mpf(10) ** (-mp.dps // 2)


def e1(fr):
    return exp(2j * pi * mpf(fr.numerator) / fr.denominator)


def say(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def cached(name, build):
    """build(), kept in CACHE/name if a cache directory was given."""
    if CACHE is None:
        return build()
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        with open(path, "rb") as fh_in:
            return pickle.load(fh_in)
    obj = build()
    dump(name, obj)
    return obj


def dump(name, obj):
    path = os.path.join(CACHE, name)
    with open(path + ".tmp", "wb") as fh_out:
        pickle.dump(obj, fh_out, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(path + ".tmp", path)


_SHARED = {}          # read by worker processes, which are forked when needed


_POOL = None


class kept_pool:
    """One set of worker processes for every pmap inside the block.  Forking a process
    costs time in proportion to the memory of this one (0.4 s each at 39 GB), so a stage
    that calls pmap many times must not fork every time.  The workers see the module
    state as it is on entry, not later changes."""

    def __init__(self, count=None):
        self.count = min(WORKERS, count or WORKERS)

    def __enter__(self):
        global _POOL
        if self.count > 1:
            from multiprocessing import Pool
            gc.freeze()
            _POOL = Pool(self.count)
        return self

    def imap(self, fn, items):
        """The results in order, as they are asked for; the workers run ahead."""
        return _POOL.imap(fn, items) if _POOL is not None else map(fn, items)

    def __exit__(self, *exc):
        global _POOL
        if _POOL is not None:
            _POOL.terminate()
            _POOL.join()
            _POOL = None
            gc.unfreeze()


def pmap(fn, items, always=False, limit=None):
    """fn over items, in WORKERS processes that see the current module state.
    Few items stay in this process unless `always` (few heavy items).  `limit`: at
    most that many processes at once (memory); a process that dies (out of memory)
    then raises here instead of leaving the others waiting for ever."""
    items = list(items)
    if limit and WORKERS > 1 and len(items) > 1:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        gc.freeze()
        try:
            with ProcessPoolExecutor(min(limit, WORKERS, len(items)),
                                     mp_context=multiprocessing.get_context("fork")) as ex:
                return list(ex.map(fn, items))
        finally:
            gc.unfreeze()
    if _POOL is not None and len(items) > 4 * WORKERS:
        return _POOL.map(fn, items, chunksize=max(1, min(256, len(items) // (8 * WORKERS))))
    if WORKERS > 1 and (len(items) > 4 * WORKERS or (always and len(items) > 1)):
        from multiprocessing import Pool
        gc.freeze()          # a collection in a worker must not touch (and so copy) the parent heap
        try:
            with Pool(min(WORKERS, len(items))) as pool:
                return pool.map(fn, items, chunksize=max(1, min(256, len(items) // (8 * WORKERS))))
        finally:
            gc.unfreeze()
    return [fn(x) for x in items]


# ------------------------------------------------------------ exact classes
def canon(b1, b2):
    """Canonical reduced basis of the positive-homothety class of Z b1 + Z b2,
    its key, and the fundamental totally positive unit of the lattice."""
    b1, b2 = reduce_basis(b1, b2)
    tau0 = b1 / b2
    best, cur, unit = None, (b1, b2), one
    while True:
        t = cur[0] / cur[1]
        bb = t.floor() + 1
        cur = (cur[1], bb * cur[1] - cur[0])
        t = cur[0] / cur[1]
        unit = unit * t
        k = (t.a, t.b)
        if best is None or k < best[0]:
            best = (k, cur)
        if t == tau0:
            break
    return best[0], best[1], unit


def pointkey(x, basis, unit):
    b1, b2 = basis
    first, best, y = None, None, x
    while True:
        u, v = coords(y, b1, b2)
        k = (u % 1, v % 1)
        if k == first:
            return best
        if first is None:
            first = k
        best = k if best is None else min(best, k)
        y = y * unit


def zbasis(gens):
    den = 1
    for g in gens:
        den = lcm(den, g.a.denominator, g.b.denominator)
    rows = [[int(g.a * den), int(g.b * den)] for g in gens]
    while True:
        nz = sorted((r for r in rows if r[0] != 0), key=lambda r: abs(r[0]))
        if len(nz) <= 1:
            break
        p = nz[0]
        for r in nz[1:]:
            q = r[0] // p[0]
            r[0] -= q * p[0]
            r[1] -= q * p[1]
    r1 = nz[0]
    g = 0
    for r in rows:
        if r[0] == 0:
            g = gcd(g, r[1])
    return QF(Fr(r1[0], den), Fr(r1[1], den), D), QF(0, Fr(g, den), D)


X0 = one / M                         # generates (1/M)O/O over O


class Cls:
    """A ray class, as the pair (lattice, point) up to totally positive
    homothety: (a^{-1} I, x0) ~ (Z tau + Z, pt), tau canonical and reduced,
    pt reduced modulo the lattice. Heights stay bounded under products."""

    def __init__(self, basis, pt, nm):
        self.latkey, (b1, b2), unit = canon(*basis)
        self.tau = b1 / b2
        self.unit = unit
        self.pt = self._red(pt / b2)
        self.nm = nm % M

    def _red(self, x):
        u, v = coords(x, self.tau, one)
        return (u % 1) * self.tau + (v % 1)

    def point(self, i, j):
        """Image of the label (i eps + j)/M."""
        return self._red((i * eps + j) * self.pt)

    def key(self, i=0, j=1):
        return (self.latkey, pointkey(self.point(i, j), (self.tau, one), self.unit))

    def __mul__(self, o):
        gens = [self.tau * o.tau, self.tau, o.tau, one]
        return Cls(zbasis(gens), self.pt * o.pt / X0, self.nm * o.nm)


_LAT, _EV = {}, {}
DUMP_EVERY = 600        # seconds between writes of the special values to the cache


def _mul_task(t):
    ci, j = t
    cj = _SHARED["base"][ci] * _SHARED["powers"][j - 1]
    return cj.key(), cj


def _key_task(t):
    """Key of the point of label (i, j) in class bi, and of minus that point."""
    bi, i, j = t
    c = _SHARED["cls"][bi]
    pt = c.point(i, j)
    return ((c.latkey, pointkey(pt, (c.tau, one), c.unit)),
            (c.latkey, pointkey(-pt, (c.tau, one), c.unit)))


def _value_task(t):
    bi, i, j = t
    c = _SHARED["cls"][bi]
    if c.latkey not in _LAT:
        _LAT[c.latkey] = Lattice(c.tau, one, eps3)
    return _LAT[c.latkey].E(c.point(i, j))


GPU_CHUNK = 128          # special values prepared by one worker task
GPU_BATCH = 150000       # integrals per call of the kernel


def _prep_task(t):
    """The special values of a chunk with their integrals left out, and the
    integrals as records for the kernel: (chunk index, values, items, value of each item)."""
    import qdl
    import qgpu
    ci, chunk = t
    pairs, group, cur = [], [], [0]

    def record(y, b):
        pairs.append((y, b))
        group.append(cur[0])
        return mpc(0)

    saved = qdl._log_phi
    qdl._log_phi = record
    try:
        pre = []
        for g, task in enumerate(chunk):
            cur[0] = g
            pre.append(_value_task(task))
    finally:
        qdl._log_phi = saved
    return ci, pre, qgpu.pack_items(pairs, _SHARED["nl"]), np.array(group, dtype=np.int32)


def gpu_values(todo, store):
    """Special values of the tasks `todo` through the GPUs; store(index, value) takes them."""
    import qgpu
    from multiprocessing import Pool
    nl = qgpu.limbs_for()
    _SHARED["nl"] = nl
    t0 = time.time()
    gp = qgpu.GpuPool(GPUS, nl)                   # before the workers are forked
    say(f"kernel with {nl} limbs ready on GPUs {GPUS} ({time.time() - t0:.0f} s)")
    chunks = [(a, todo[a:a + GPU_CHUNK]) for a in range(0, len(todo), GPU_CHUNK)]
    stat = {"fallback": 0, "values": 0}

    def take():
        starts, vals = gp.result()
        flat = [a + g for a, cnt in starts for g in range(cnt)]
        for idx, v in zip(flat, vals):
            if v is None:                         # too many bits lost: the CPU path adds guard bits
                v = _value_task(todo[idx])
                stat["fallback"] += 1
            store(idx, v)
        stat["values"] += len(vals)

    def flush(acc):
        if not acc:
            return
        off, groups, starts, pre = 0, [], [], []
        for a, p, items, group in acc:
            groups.append(group + off)
            off += len(p)
            pre.extend(p)
            starts.append((a, len(p)))
        gp.submit(starts, np.concatenate([x[2] for x in acc]), np.concatenate(groups), pre)
        acc.clear()

    # at most `window` chunks are prepared ahead of the kernels, so the memory
    # stays bounded when the GPUs are the slower side
    window = 4 * WORKERS
    with Pool(min(WORKERS, max(1, len(chunks)))) as pool:
        waiting, it = deque(), iter(chunks)

        def feed():
            while len(waiting) < window:
                c = next(it, None)
                if c is None:
                    return
                waiting.append(pool.apply_async(_prep_task, (c,)))

        acc, count = [], 0
        feed()
        while waiting:
            ci, pre, items, group = waiting.popleft().get()
            feed()
            acc.append((ci, pre, items, group))
            count += len(items)
            if count >= GPU_BATCH:
                flush(acc)
                count = 0
            while gp.pending > 3 * len(GPUS):
                take()
        flush(acc)
        while gp.pending:
            take()
    wall = time.time() - t0
    STATS["gpu"] = {"devices": GPUS, "limbs": nl, "integrals": gp.integrals,
                    "kernel_seconds": round(gp.kernel_seconds, 2), "seconds": round(wall, 1),
                    "values_on_cpu": stat["fallback"]}
    say(f"{stat['values']} special values = {gp.integrals} integrals on {len(GPUS)} GPUs: {wall:.1f} s,"
        f" of which the kernels ran {gp.kernel_seconds:.1f} GPU-seconds; {stat['fallback']} values redone on the CPU")
    gp.close()


def evaluate(requests):
    """Fill _EV for the requests (key, key of minus the point, the same two keys in
    the complex conjugate class, class index, i, j). One value is computed for the
    up to four that follow from it:
      E(-x) = 1/conj(E(x))    (E(x)E(-x) = 1/<x>, conj E(x) = E(x)<x>),
      the value in the conjugate class is conj(E(x))    (see main),
      and the value at minus the point there is 1/E(x).
    With a cache directory the values are written out every ten minutes and a
    later run starts from them."""
    tasks, derived = {}, {}
    for k, k2, kc, kc2, bi, i, j in requests:
        if k in tasks or k in derived:
            continue
        tasks[k] = (bi, i, j)
        for other, how in ((k2, 1), (kc, 2), (kc2, 3)):
            if other != k and other not in tasks and other not in derived:
                derived[other] = (k, how)
    name = f"values_{M}_{mp.dps}.pkl"
    if CACHE and os.path.exists(os.path.join(CACHE, name)):
        with open(os.path.join(CACHE, name), "rb") as fh_in:
            _EV.update(pickle.load(fh_in))
        say(f"{sum(1 for k in tasks if k in _EV)} of {len(tasks)} special values read from the cache")
    keys = [k for k in tasks if k not in _EV]
    t_start = t_dump = t_say = time.time()

    done = [0]

    def store(idx, v):
        nonlocal t_dump, t_say
        _EV[keys[idx]] = v
        done[0] += 1
        now = time.time()
        if now - t_say > 120:
            rate = done[0] / (now - t_start)
            say(f"special values {done[0]}/{len(keys)}, {rate:.1f}/s, about"
                f" {(len(keys) - done[0]) / rate / 60:.0f} min left")
            t_say = now
        if CACHE and now - t_dump > DUMP_EVERY:
            dump(name, {k: _EV[k] for k in tasks if k in _EV})
            t_dump = time.time()

    def collect(results):
        for idx, v in enumerate(results):
            store(idx, v)

    if GPUS and keys:
        gpu_values([tasks[k] for k in keys], store)
    elif WORKERS > 1 and len(keys) > 4 * WORKERS:
        from multiprocessing import Pool
        with Pool(WORKERS) as pool:
            collect(pool.imap(_value_task, [tasks[k] for k in keys], chunksize=8))
    else:
        collect(map(_value_task, [tasks[k] for k in keys]))
    if CACHE and keys:
        dump(name, {k: _EV[k] for k in tasks})
    for other, (k, how) in derived.items():
        v = _EV[k]
        _EV[other] = 1 / v.conjugate() if how == 1 else v.conjugate() if how == 2 else 1 / v
    STATS["E"] += len(tasks)


# ------------------------------------------------------------ the group
def reduced_numbers():
    """All tau = (b + sqrt D)/(2a) with tau > 1 > tau' > 0 and a tau^2 - b tau + c
    primitive of discriminant D: the reduced bases of the lattices with
    multiplier ring Z[eps]. With s = a + c, delta = a - c: (b-s)(b+s) = D - delta^2."""
    out = []
    for delta in range(-isqrt(D), isqrt(D) + 1):
        N = D - delta * delta
        for u in range(1, isqrt(N) + 1):
            if N % u or (u + N // u) % 2:
                continue
            b, s = (u + N // u) // 2, (N // u - u) // 2
            if (s + delta) % 2 or s <= abs(delta):
                continue
            a, c = (s + delta) // 2, (s - delta) // 2
            if gcd(a, gcd(b, c)) == 1 and (2 * a - b) ** 2 < D:
                out.append(QF(Fr(b, 2 * a), Fr(1, 2 * a), D))
    return out


def ray_class_number():
    """Order of the ray class group of Z[eps] modulo M and both real places:
    h+ |(O/M)^*| / (order of the fundamental totally positive unit modulo M),
    h+ = number of cycles of reduced numbers. Returns (order, h+)."""
    todo = {(t.a, t.b): t for t in reduced_numbers()}
    h = 0
    while todo:
        _, t0 = todo.popitem()
        h += 1
        t = 1 / (t0.floor() + 1 - t0)
        while t != t0:
            del todo[(t.a, t.b)]
            t = 1 / (t.floor() + 1 - t)
    nunits = sum(1 for x in range(M) for y in range(M)
                 if gcd(x * x + (M - 1) * x * y + y * y, M) == 1)
    _, _, u = canon(eps, one)
    y = 2 * u.b
    x = u.a - y * Fr(M - 1, 2)                      # u = x + y eps
    assert x.denominator == 1 and y.denominator == 1
    x, y = int(x) % M, int(y) % M
    cur, k = (x, y), 1
    while cur != (1 % M, 0):
        cur = ((cur[0] * x - cur[1] * y) % M,
               (cur[0] * y + cur[1] * x + (M - 1) * cur[1] * y) % M)
        k += 1
    assert nunits % k == 0
    return h * nunits // k, h


def superlattices(maxidx):
    """Z[eps]-stable superlattices of Z[eps] of index p or p^2, p prime not
    dividing M * conductor (inverses of the prime ideals and of p itself)."""
    for m in range(2, maxidx + 1):
        if gcd(m, M * FCOND) != 1:
            continue
        p = next(q for q in range(2, m + 1) if m % q == 0)
        if m not in (p, p * p):
            continue
        for a in range(1, m + 1):
            if m % a:
                continue
            c = m // a
            for b in range(c):
                v1 = eps / a
                v2 = one / c - eps * Fr(b, a * c)
                if all(u.denominator == 1 and w.denominator == 1
                       for u, w in (coords(eps * v, v1, v2) for v in (v1, v2))):
                    yield m, (v1, v2)


def ray_class_group(order):
    """Elements keyed exactly, with exponent vectors on generators g_i that
    satisfy g_i^{r_i} = prod_{j<i} g_j^{rel_ij}; stops at the known order."""
    ident = Cls((eps, one), X0, 1)
    elems = {ident.key(): (ident, ())}
    gens = []
    for m, basis in superlattices(MAXIDX):
        if len(elems) == order:
            break
        g = Cls(basis, X0, m)
        if g.key() in elems:
            continue
        powers, cur = [g], g
        while cur.key() not in elems:
            cur = cur * g
            powers.append(cur)
        r = len(powers)
        rel = elems[cur.key()][1]
        base = list(elems.items())
        _SHARED["base"], _SHARED["powers"] = [c for _, (c, _) in base], powers
        prods = pmap(_mul_task, [(ci, j) for ci in range(len(base)) for j in range(1, r)])
        new = {}
        for ci, (k, (c, ex)) in enumerate(base):
            new[k] = (c, ex + (0,))
            for j in range(1, r):
                kj, cj = prods[ci * (r - 1) + j - 1]
                new[kj] = (cj, ex + (j,))
        assert len(new) == r * len(elems)
        elems = new
        gens.append((r, rel + (0,) * (len(gens) - len(rel))))
        if order > 20000:
            say(f"prime ideal of norm {m}: relative order {r}, {len(elems)} of {order} classes")
    _SHARED.pop("base", None)
    _SHARED.pop("powers", None)
    assert len(elems) == order, (f"found {len(elems)} of {order} ray classes from prime ideals"
                                 f" of norm <= {MAXIDX}: raise max_index")
    s = len(gens)
    return [(c, ex + (0,) * (s - len(ex))) for c, ex in elems.values()], gens


def diagonalise(gens):
    """Z^s / (relations) = prod Z/dims[t]: exponent vector x -> x.V mod dims."""
    s = len(gens)
    A = [[0] * s for _ in range(s)]
    for i, (r, rel) in enumerate(gens):
        A[i][i] = r
        for j in range(i):
            A[i][j] = -rel[j]
    V = [[int(i == j) for j in range(s)] for i in range(s)]
    for t in range(s):
        while True:
            _, pi_, pj = min((abs(A[i][j]), i, j) for i in range(t, s) for j in range(t, s) if A[i][j])
            A[t], A[pi_] = A[pi_], A[t]
            for row in A + V:
                row[t], row[pj] = row[pj], row[t]
            clean = True
            for i in range(t + 1, s):
                q = A[i][t] // A[t][t]
                if q:
                    A[i] = [x - q * y for x, y in zip(A[i], A[t])]
                clean &= A[i][t] == 0
            for j in range(t + 1, s):
                q = A[t][j] // A[t][t]
                if q:
                    for row in A + V:
                        row[j] -= q * row[t]
                clean &= A[t][j] == 0
            if clean:
                break
    return [abs(A[t][t]) for t in range(s)], V


def prime_powers(q):
    out, p = [], 2
    while p * p <= q:
        if q % p == 0:
            pe = 1
            while q % p == 0:
                q //= p
                pe *= p
            out.append(pe)
        p += 1
    return out + ([q] if q > 1 else [])


PLAIN_TRANSFORM = False      # True: no radix-2 steps (for tests)


def _fft2(a, w):
    """In place: a[t] <- sum_y w[1]^(t y) a_in[y], len(a) = len(w) a power of two, a given
    in bit-reversed order, w[j] = w[1]^j."""
    q = len(a)
    half, step = 1, q // 2
    while half < q:
        for start in range(0, q, 2 * half):
            k = 0
            for j in range(start, start + half):
                u, v = a[j], a[j + half] * w[k]
                a[j], a[j + half] = u + v, u - v
                k += step
        half *= 2
        step //= 2
    return a


class Product:
    """prod Z/dims[i], elements and characters both numbered in mixed radix;
    the pairing is <c, b> = sum c_i b_i / dims[i] (mod 1)."""

    def __init__(self, dims):
        self.dims = tuple(dims)
        self.n = prod(dims)
        self.strides = []
        st = 1
        for q in dims:
            self.strides.append(st)
            st *= q
        self.dig = [tuple((c // st) % q for st, q in zip(self.strides, dims)) for c in range(self.n)]
        self.DIG = np.array(self.dig, dtype=np.int64).reshape(self.n, len(dims))
        self.ST = np.array(self.strides, dtype=np.int64)
        self.Q = np.array(dims, dtype=np.int64)
        self.ord = [lcm(*(q // gcd(a, q) for a, q in zip(dg, dims))) for dg in self.dig]
        self.weight = [sum(1 for a in dg if a) for dg in self.dig]

    def enc(self, t):
        return sum(a * st for a, st in zip(t, self.strides))

    def mul(self, a, b):
        return self.enc([(x + y) % q for x, y, q in zip(self.dig[a], self.dig[b], self.dims)])

    def div(self, a, b):
        return self.enc([(x - y) % q for x, y, q in zip(self.dig[a], self.dig[b], self.dims)])

    def pow(self, a, k):
        return self.enc([(x * k) % q for x, q in zip(self.dig[a], self.dims)])

    def transform(self, vals, sign):
        """out[c] = sum_b e(sign <c, b>) vals[b], one axis at a time (MPC)."""
        with gmpy2.context(gmpy2.get_context(), precision=mp.prec + 16):
            x = [gmpy2.mpc(_to_mpfr(v.real), _to_mpfr(v.imag)) for v in map(mpc, vals)]
            two_pi = 2 * gmpy2.const_pi()
            for st, q in zip(self.strides, self.dims):
                w = [gmpy2.mpc(gmpy2.cos(two_pi * j / q), sign * gmpy2.sin(two_pi * j / q)) for j in range(q)]
                if q >= 8 and q & (q - 1) == 0 and not PLAIN_TRANSFORM:
                    bits = q.bit_length() - 1                 # radix 2: q log q instead of q^2
                    rev = [int(format(j, f"0{bits}b")[::-1], 2) for j in range(q)]
                    for hi in range(0, self.n, st * q):
                        for lo in range(hi, hi + st):
                            x[lo:lo + st * q:st] = _fft2([x[lo + st * r] for r in rev], w)
                    continue
                rows = [[w[(t * y) % q] for y in range(q)] for t in range(q)]
                for hi in range(0, self.n, st * q):
                    for lo in range(hi, hi + st):
                        fib = x[lo:lo + st * q:st]
                        x[lo:lo + st * q:st] = [sum(map(mul, row, fib)) for row in rows]
            return [mpc(_from_mpfr(v.real), _from_mpfr(v.imag)) for v in x]


# ------------------------------------------------------------ conjugation
_CYC, _PP, _UNITS = {}, {}, {}


def units(m):
    if m not in _UNITS:
        _UNITS[m] = [k for k in range(m) if gcd(k, m) == 1]
    return _UNITS[m]


def prime_power_tables(q):
    """For Z[zeta_q], q a prime power, basis 1, zeta, ..., zeta^(phi-1), embeddings
    zeta -> e(k/q): the matrix A taking values to coordinates (exact inverse of
    the trace form, times the conjugate transpose), the matrix taking coordinates
    back to values, and the absolute row sums of A."""
    if q not in _PP:
        ks = units(q)
        phi = len(ks)
        rt = [e1(Fr(j, q)) for j in range(q)]
        ram = [round(sum(float(rt[(j * k) % q].real) for k in ks)) for j in range(q)]   # Tr zeta^j
        g = [[Fr(ram[(j - i) % q]) for j in range(phi)] + [Fr(int(i == j)) for j in range(phi)]
             for i in range(phi)]
        for c in range(phi):                              # Gauss-Jordan over Q
            p = next(r for r in range(c, phi) if g[r][c] != 0)
            g[c], g[p] = g[p], g[c]
            g[c] = [x / g[c][c] for x in g[c]]
            for r in range(phi):
                if r != c and g[r][c] != 0:
                    fac = g[r][c]
                    g[r] = [x - fac * y for x, y in zip(g[r], g[c])]
        ginv = [[mpf(x.numerator) / x.denominator for x in row[phi:]] for row in g]
        A = [[sum(ginv[j][i] * rt[(-i * k) % q] for i in range(phi) if ginv[j][i]) for k in ks]
             for j in range(phi)]
        back = [[rt[(j * k) % q] for j in range(phi)] for k in ks]
        with gmpy2.context(gmpy2.get_context(), precision=mp.prec + 16):
            _PP[q] = (ks, [[_gm(x) for x in row] for row in A], [[_gm(x) for x in row] for row in back],
                      [sum(abs(x) for x in row) for row in A])
    return _PP[q]


def _gm(v):
    v = mpc(v)
    return gmpy2.mpc(_to_mpfr(v.real), _to_mpfr(v.imag))


def _along(x, dims, axis, mat):
    """Apply the square matrix mat along one axis of the row-major array x."""
    st = prod(dims[axis + 1:])
    q = dims[axis]
    out = list(x)
    for hi in range(0, len(x), st * q):
        for lo in range(hi, hi + st):
            fib = x[lo:lo + st * q:st]
            out[lo:lo + st * q:st] = [sum(map(mul, row, fib)) for row in mat]
    return out


def cyclotomic(m):
    """Z[zeta_m] as the tensor product of Z[zeta_q] over the prime powers q of m:
    units k of Z/m, their positions in the tensor array (k mod q)_q, the axis
    lengths, the per-axis tables, and for every coordinate the product of the
    row sums (how much a coordinate can exceed the values it is computed from)."""
    if m not in _CYC:
        qs = prime_powers(m)
        tabs = [prime_power_tables(q) for q in qs]
        dims = [len(t[0]) for t in tabs]
        idx = [{k: r for r, k in enumerate(t[0])} for t in tabs]
        strides = [prod(dims[a + 1:]) for a in range(len(dims))]
        ks = units(m)
        pos = [sum(ix[k % q] * st for ix, q, st in zip(idx, qs, strides)) for k in ks]
        amp = [mpf(1)]
        for t in tabs:
            amp = [x * y for x in amp for y in t[3]]
        _CYC[m] = (ks, pos, dims, tabs, amp)
    return _CYC[m]


def conj_orbit(vals, m, bound, size):
    """vals[r] are the values of an element z of O_K (x) Z[zeta_m] at the
    embeddings (sqrt(D0) > 0, zeta -> e(k_r/m)), k_r the units of Z/m, each of
    modulus <= bound at the embeddings with sqrt(D0) < 0 and each trusted to
    size * 10^-digits. Returns the values at (sqrt(D0) < 0, zeta -> e(k_r/m))
    and whether z = 0.

    The coordinates of z on the basis prod_q zeta_q^(j_q) are in O_K; they come
    from the values by one small matrix per prime power q of m, are rounded,
    conjugated, and taken back to values the same way."""
    ks, pos, dims, tabs, amp = cyclotomic(m)
    tiny = mpf(10) ** (-mp.dps + 8)
    # z = 0 without rounding: a coordinate c != 0 in O_K with |c'| <= B has |c| >= 1/B,
    # and the coordinates are at most max(amp) times the values
    amax = max(amp)
    big = 2 * max(max(abs(v.real), abs(v.imag)) for v in vals)
    if (big + size * tiny) * amax * amax * bound < 0.5:
        STATS["zeros"] += len(ks)
        STATS["maxdigits"] = max(STATS["maxdigits"],
                                 float(mp.log10(max(1, amax * size) * amax * bound)) + 9)
        STATS["orbits"] += 1
        return [mpc(0)] * len(ks), True
    with gmpy2.context(gmpy2.get_context(), precision=mp.prec + 16):
        x = [None] * len(ks)
        for r, v in enumerate(vals):
            x[pos[r]] = _gm(v)
        for axis, t in enumerate(tabs):
            x = _along(x, dims, axis, t[1])
        zero = True
        for j, c in enumerate(x):
            scale = max(1, amp[j] * size)
            B = amp[j] * bound
            if abs(_from_mpfr(c.imag)) > scale * tiny:
                raise NeedDigits(f"coordinate not real: {float(c.imag):.3e}")
            a, b = recognise(_from_mpfr(c.real), B, D0, scale)
            STATS["rec"] += 1
            STATS["maxdigits"] = max(STATS["maxdigits"], float(mp.log10(scale * B)) + 9)
            zero &= (a == 0 and b == 0)
            x[j] = gmpy2.mpc(_to_mpfr(conj_val(a, b, D0)))
        for axis, t in enumerate(tabs):
            x = _along(x, dims, axis, t[2])
        out = [mpc(_from_mpfr(x[p].real), _from_mpfr(x[p].imag)) for p in pos]
    STATS["orbits"] += 1
    return out, zero


# ------------------------------------------------------------ the base orbit on a device
_OPEN = []           # servers started by main(), closed by the caller
qalg = None          # gpu/qalg.py, when the algebra runs on a device


def device_algebra():
    """A process that owns the first device and holds the arrays of the algebra (gpu/qalg.py)."""
    global qalg
    import okround
    import qalg
    from types import SimpleNamespace
    hooks = SimpleNamespace(cyclotomic=cyclotomic, prime_powers=prime_powers, reduced=okround._reduced, D0=D0,
                            NeedDigits=NeedDigits,
                            from_gm=lambda x: mpc(_from_mpfr(x.real), _from_mpfr(x.imag)))
    alg = qalg.start(hooks, device=GPUS[0])
    _OPEN.append(alg)
    return alg


class OnDevice:
    """An array of the algebra that stays on the device: read like a list; the elements
    are fetched when they are asked for, and kept."""

    def __init__(self, alg, name, n):
        self.alg, self.name, self.n, self.have, self.full = alg, name, n, {}, None

    def __len__(self):
        return self.n

    def many(self, idx):
        if self.full is None:
            new = sorted({int(i) for i in idx} - self.have.keys())
            if new:
                self.have.update(zip(new, qalg.unpack(self.alg.take(self.name, new), self.alg.nl)))

    def __getitem__(self, i):
        if self.full is not None:
            return self.full[i]
        if i not in self.have:
            self.many([i])
        return self.have[i]

    def load(self):
        """Everything, as a list."""
        if self.full is None:
            self.full = qalg.unpack(self.alg.download(self.name), self.alg.nl)
        return self.full


def orbit_tables(G):
    """For every order m: the characters of order m as rows, one Galois orbit {c^k} per row,
    in the positions that cyclotomic(m) gives the units k."""
    order = np.array(G.ord)
    seen = np.zeros(G.n, dtype=bool)
    out = {}
    for m in sorted(set(G.ord)):
        ks, pos = cyclotomic(m)[:2]
        kk, posn = np.array(ks, dtype=np.int64), np.array(pos, dtype=np.int64)
        rows = []
        for ci in np.nonzero(order == m)[0].tolist():
            if seen[ci]:
                continue
            orb = ((G.DIG[ci][None, :] * kk[:, None]) % G.Q) @ G.ST
            seen[orb] = True
            row = np.empty(len(ks), dtype=np.int32)
            row[posn] = orb
            rows.append(row)
        out[m] = np.array(rows, dtype=np.int32).reshape(len(rows), len(ks))
    assert seen.all()
    return out


# ------------------------------------------------------------ label orbits
def _noise(pairs):
    """Size of the terms a product of resolvents is made of; one (largest resolvent,
    sum of the moduli of the values it is a sum of) per factor."""
    return prod(a for a, _ in pairs) * sum(r / a for a, r in pairs)


def _orbit_values(o):
    """sigma_b(y_o) for every class b; the index after the label orbits is zeta_M."""
    S = _SHARED
    if o == len(S["okeys"]):
        return [S["rtM"][2 * c.nm] for c in S["cls"]]
    E0 = S["E0"]
    return [_EV[k] / E0 for k in S["okeys"][o]]


def _pack_task(o):
    """The values of orbit o as records for the device."""
    return qalg.pack(_orbit_values(o), qalg.qgpu.limbs_for())


def _size_task(o):
    a = [abs(v) for v in _orbit_values(o)]
    return sum(a), min(a), max(a)


def _orbit_task(o):
    """A label orbit o >= 1 (or zeta_M) once the base orbit is solved:
    rho_chibar(y_o) = [rho_chi(y_0) rho_chibar(y_o)]' / rho_chi(y_0); where rho_chi(y_0) = 0,
    rho_chi1(y_0) rho_chi2(y_0) rho_(chi1 chi2)^-1(y_o) instead. Returns the conjugated
    values at the classes that labels need, the range of their moduli, and counts."""
    S = _SHARED
    G, fh0, gh, supp, inv, support = S["G"], S["fh0"], S["gh"], S["supp"], S["inv"], S["support"]
    n, size2, raw, amp0, cord = G.n, S["size2"], S["raw"], S["amp0"], G.ord
    before = dict(STATS)
    fho = G.transform(_orbit_values(o), -1)
    amp_o = max(abs(v) for v in fho)
    pair = _noise([(amp0, raw[0]), (amp_o, raw[o])])
    trip = _noise([(amp0, raw[0]), (amp0, raw[0]), (amp_o, raw[o])])
    go = [mpc(0)] * n
    done = bytearray(n)
    T, fallbacks = {}, 0
    for ci in range(n):
        if done[ci]:
            continue
        if supp[ci]:
            m = cord[ci]
            cs = [G.pow(ci, k) for k in units(m)]
            res, zero = conj_orbit([fh0[a] * fho[inv[a]] for a in cs], m, n * n * size2[0] * size2[o], pair)
            for a, v in zip(cs, res):
                done[a] = 1
                if not zero:
                    go[inv[a]] = v / gh[a]
            continue
        if max(abs(fho[inv[G.pow(ci, k)]]) for k in units(cord[ci])) < tol():
            continue
        for cj in support:
            ck = G.div(ci, cj)
            if supp[ck]:
                if (cj, ck) not in T:
                    m = lcm(cord[cj], cord[ck])
                    prs = [(G.pow(cj, k), G.pow(ck, k)) for k in units(m)]
                    res, zero = conj_orbit([fh0[a] * fh0[b] * fho[inv[G.mul(a, b)]] for a, b in prs],
                                           m, (n * size2[0]) ** 2 * n * size2[o], trip)
                    for (a, b), v in zip(prs, res):
                        T[a, b] = T[b, a] = (v, zero)
                t, zero = T[cj, ck]
                if not zero:
                    go[inv[ci]] = t / (gh[cj] * gh[ck])
                fallbacks += 1
                break
        else:
            raise AssertionError("cannot synchronise orbit: no usable product")
    del fho, T
    g = G.transform(go, 1)
    del go
    out = {"vals": [g[bi] / n for bi in S["need_idx"][o]], "fallbacks": fallbacks,
           "stats": {k: STATS[k] - before[k] for k in ("rec", "orbits", "zeros")},
           "maxdigits": STATS["maxdigits"], "pid": os.getpid()}
    if o < len(S["okeys"]):
        a = [abs(v) for v in g]
        out["mods"] = (min(a) / n, max(a) / n)
    return out


# ------------------------------------------------------------ main
def _proj_task(j):
    """The entries Pi[y, (y + j) % M], y = 0..M-1: a sum over the labels (i, j)."""
    rtM, kz, coef = _SHARED["rtM"], _SHARED["kz"], _SHARED["coef"][j]
    out = [mpc(1) / M if j == 0 else mpc(0) for _ in range(M)]
    for i in range(M):
        c = coef[i]
        if c is None:
            continue
        for y in range(M):
            out[y] += c * rtM[2 * (kz * i * y % M)]
    return out


def _check_task(j):
    """Of the projector P: the largest | |tr P D_(i,j)|^2 - 1/(M+1) | over i, and the
    squares of the norms of row j of P*P - P and of P - P^+."""
    P, cols, rtM = _SHARED["P"], _SHARED["cols"], _SHARED["rtM"]
    err = mpf(0)
    diag = [P[(y + j) % M][y] for y in range(M)]
    for i in range(M):
        if (i, j) != (0, 0):
            tr = mp.fdot(diag, [rtM[2 * (i * y % M)] for y in range(M)])
            err = max(err, abs(abs(tr) ** 2 - mpf(1) / (M + 1)))
    row = P[j]
    idem = sum(abs(mp.fdot(row, cols[c]) - row[c]) ** 2 for c in range(M))
    herm = sum(abs(row[c] - cols[j][c].conjugate()) ** 2 for c in range(M))
    return err, idem, herm


def rho2(i, j):
    """(-1)^(i+j) e_{2M}(i^2+j^2) = e_{2M}(rho2)."""
    return (i * i + j * j + M * (i + j)) % (2 * M)


def main():
    t0 = time.time()
    print(f"M={M} K=Q(sqrt{D0}) conductor of Z[eps]={FCOND}")
    n, hplus = ray_class_number()
    elems, gens = cached(f"group_{M}.pkl", lambda: ray_class_group(n))
    assert len(elems) == n

    # direct-product coordinates with prime-power factors
    diag, V = diagonalise(gens)
    axes = [(t, q) for t, dt in enumerate(diag) for q in prime_powers(dt)]
    G = Product([q for _, q in axes])
    assert G.n == n
    cls = [None] * n
    for c, ex in elems:
        y = [sum(ex[i] * V[i][t] for i in range(len(gens))) for t in range(len(gens))]
        bi = G.enc([y[t] % q for t, q in axes])
        assert cls[bi] is None
        cls[bi] = c
    mexp = lcm(*G.dims)
    # products of three resolvents, each at most n eps^(3/2) in size at either place,
    # in coordinates on Z[zeta_m], m | mexp; the constants are fitted to the digits
    # needed for M <= 58 and are too small for large M: the estimate made after the
    # special values catches a miss, and the run restarts with more digits (see
    # __main__; --estimate makes that first pass cheap)
    mp.dps = DIGITS or max(30, ceil(6 * log10(n) + 13 * log10(M) + 1.5 * log10(mexp)) + 2)
    E0 = sqrt(eps3.val())
    print(f"ray class group: order {n} (narrow class number {hplus}), cyclic factors"
          f" {sorted(G.dims, reverse=True)}, exponent {mexp}; {mp.dps} digits  ({time.time() - t0:.0f} s)")

    # label orbits: base label of each, and for every label its orbit and class index
    _SHARED["cls"] = cls

    def label_orbits():
        labels = [(i, j) for i in range(M) for j in range(M) if (i, j) != (0, 0)]
        labkey = dict(zip(labels, (k for k, _ in pmap(_key_task, [(0, i, j) for i, j in labels]))))
        orbits, okeys, where = [], [], {}
        for (i, j) in labels:
            if (i, j) in where:
                continue
            keys = pmap(_key_task, [(bi, i, j) for bi in range(n)])
            keymap = {k: bi for bi, (k, _) in enumerate(keys)}
            assert len(keymap) == n or (i, j) != (0, 1)
            o = len(orbits)
            orbits.append((i, j))
            okeys.append(keys)
            for p, k in labkey.items():
                if p not in where and k in keymap:
                    where[p] = (o, keymap[k])
            if len(orbits) % 8 == 0:
                say(f"label orbits: {len(orbits)} found, {len(where)} of {M * M - 1} labels placed")
        assert len(where) == M * M - 1
        return orbits, okeys, where

    def label_orbits_pooled():
        with kept_pool():
            return label_orbits()

    orbits, okeys, where = cached(f"labels_{M}.pkl", label_orbits_pooled)
    print(f"label orbits (base labels): {orbits}  ({time.time() - t0:.0f} s)", flush=True)

    # Complex conjugation at this real place is the class of (g), g = 1 mod M, g < 0
    # here and g > 0 at the other place: sigma_(cc b)(y) = conj(sigma_b(y)) for every y,
    # so the values of the class cc*b are the conjugates of those of b.
    g = one + M * (one - eps)
    assert g.val() < 0 < g.conj().val()
    at = {k: bi for bi, (k, _) in enumerate(okeys[0])}
    cc = at[Cls((eps / g, one / g), X0, M - 1).key()]
    assert cls[cc].nm == M - 1 and G.mul(cc, cc) == at[Cls((eps, one), X0, 1).key()]
    mate = (((G.DIG + G.DIG[cc]) % G.Q) @ G.ST).tolist()
    # A value costs one integral per step of the continued fraction of its lattice, and
    # the lattices of b and cc*b differ: classes with the shorter cycle go first, so
    # that evaluate() computes the cheaper value of each pair.
    steps = {}
    for c in cls:
        if c.latkey not in steps:
            steps[c.latkey] = len(Lattice(c.tau, one, eps3).cyc)
    order = sorted(range(n), key=lambda bi: steps[cls[bi].latkey])

    # values at the first real place: f[o][b] = sigma_b(y_o), y_o = E_I(base_o)/E_I(0)
    evaluate([(*keys[bi], *keys[mate[bi]], bi, i, j)
              for (i, j), keys in zip(orbits, okeys) for bi in order])
    okeys = [[k for k, _ in keys] for keys in okeys]
    rtM = [e1(Fr(j, 2 * M)) for j in range(2 * M)]
    nf = len(orbits) + 1                                      # the label orbits and zeta_M
    size2 = [E0] * len(orbits) + [mpf(1)]                     # moduli at the other place
    t_values = time.time() - t0
    # only the base orbit is kept in this process; the others are worked on, one
    # process each, when the base orbit is solved (_orbit_task)
    _SHARED.update(okeys=okeys, E0=E0, rtM=rtM)
    f0 = _orbit_values(0)
    a0 = [abs(v) for v in f0]
    stats = [(sum(a0), min(a0), max(a0))] + pmap(_size_task, range(1, nf), always=True)
    raw = [st[0] for st in stats]                             # sums of the moduli of the values
    print(f"{STATS['E']} special values computed for {len(_EV)} distinct points, moduli"
          f" {mp.nstr(min(st[1] for st in stats[:-1]), 3)} .. {mp.nstr(max(st[2] for st in stats[:-1]), 3)}"
          f"  ({time.time() - t0:.0f} s)", flush=True)

    alg = device_algebra() if DEVICE_ALGEBRA else None
    if alg:
        alg.upload("F", qalg.pack(f0, alg.nl))
        alg.transform("F", G.dims, -1)
        fh = {0: OnDevice(alg, "F", n)}
        amp = {0: abs(qalg.unpack(alg.extremes("F"), alg.nl)[1])}
    else:
        fh = {0: G.transform(f0, -1)}
        amp = {0: max(abs(v) for v in fh[0])}                 # size of the resolvents of the base orbit
    del f0, a0

    def noise(*os_):
        """Size of the terms a product of resolvents of the orbits os_ is made of."""
        return _noise([(amp[o], raw[o]) for o in os_])

    # digits the largest rounding will need: fail now rather than after the algebra
    # (for the other orbits the resolvents are bounded by the sums they come from)
    gain = max(cyclotomic(mexp)[4])
    need = max([gain * gain * noise(0, 0, 0) * (n * size2[0]) ** 3,
                gain * gain * noise(0, 0) * n * n * size2[0] ** 2]
               + [gain * gain * _noise([(amp[0], raw[0]), (raw[o], raw[o])]) * n * n * size2[0] * size2[o]
                  for o in range(1, nf)])
    need = float(mp.log10(need)) + 9
    print(f"largest rounding will need about {need:.0f} digits; working with {mp.dps}", flush=True)
    if ESTIMATE:
        return True
    if need > mp.dps:
        err = NeedDigits(f"estimate {need:.0f}")
        err.digits = ceil(need) + 6
        raise err

    inv = [G.pow(ci, -1) for ci in range(n)]
    cord = G.ord
    _W, _Z, _T = {}, {}, {}

    def Wc(o, ci):
        """Conjugate of rho_chi(y_0) rho_chibar(y_o), and whether it is zero."""
        if alg and o == 0:
            return Wdev[ci], bool(wzero[ci])
        if (o, ci) not in _W:
            m = cord[ci]
            cs = [G.pow(ci, k) for k in units(m)]
            res, zero = conj_orbit([fh[0][a] * fh[o][inv[a]] for a in cs], m,
                                   n * n * size2[0] * size2[o], noise(0, o))
            for a, v in zip(cs, res):
                _W[o, a] = (v, zero)
        return _W[o, ci]

    def triple(cache, o, ci, cj):
        """Conjugate of rho_chi(y_0) rho_psi(y_0) rho_(chi psi)^-1(y_o)."""
        if (o, ci, cj) not in cache:
            m = lcm(cord[ci], cord[cj])
            prs = [(G.pow(ci, k), G.pow(cj, k)) for k in units(m)]
            if alg and o == 0:
                fh[0].many([x for a, b in prs for x in (a, b, inv[G.mul(a, b)])])
            res, zero = conj_orbit([fh[0][a] * fh[0][b] * fh[o][inv[G.mul(a, b)]] for a, b in prs],
                                   m, (n * size2[0]) ** 2 * n * size2[o], noise(0, 0, o))
            for (a, b), v in zip(prs, res):
                cache[o, a, b] = cache[o, b, a] = (v, zero)
        return cache[o, ci, cj]

    # resolvents of y_0 at the second real place:
    #   G(chi psi) = W'(chi psi) G(chi) G(psi) / Z'(chi, psi),  Z = rho_chi rho_psi rho_(chi psi)^-1
    gh = [None] * n
    gh[0] = conj_orbit([fh[0][0]], 1, n * size2[0], raw[0])[0][0]

    def merge(st):
        for k in ("rec", "zeros", "orbits"):
            STATS[k] += st[k]
        STATS["maxdigits"] = max(STATS["maxdigits"], st["maxdigits"])

    if alg:        # every W(0, .) at once: one block per Galois orbit of characters
        tables = orbit_tables(G)
        INV = np.array(inv, dtype=np.int32)
        alg.zeros("W", n)
        wzero = np.zeros(n, dtype=bool)
        for m, T in tables.items():
            zero, st = alg.conj(m, [("F", T), ("F", INV[T])], n * n * size2[0] * size2[0], noise(0, 0),
                                scatter=("W", T))
            wzero[T] = zero[:, None]
            merge(st)
        Wdev = OnDevice(alg, "W", n)
        supp = (~wzero).tolist()
    else:
        supp = [not Wc(0, ci)[1] for ci in range(n)]
    if n > 20000:
        say(f"products W rounded: {STATS['rec']} numbers")
    assert supp[0], "the trace of the base overlap vanishes"
    if alg:                 # a zero divisor would vanish at some embeddings only
        # |v| >= 2^(e - 1) for the exponent e of the larger part: look at the small ones only
        small = alg.exponents("W") <= int(mp.floor(mp.log(tol(), 2))) + 2
        doubt = np.nonzero(~wzero & small)[0].tolist()
        Wdev.many(doubt)
    else:
        doubt = range(n)
    for ci in doubt:
        assert not supp[ci] or abs(Wc(0, ci)[0]) > tol(), "resolvent product vanishes at one embedding"
    zeros = n - sum(supp)
    todo = sorted((ci for ci in range(1, n) if supp[ci]), key=lambda c: (G.weight[c], c))
    steps, free = [], []

    def solve(t, c, s):
        zc, zero = triple(_Z, 0, c, s)
        if zero:
            return False
        gh[t] = Wc(0, t)[0] * gh[c] * gh[s] / zc
        return True

    def propagate():
        """t = c s with s a step and c solved; orbits already rounded first."""
        nonlocal todo
        any_progress, progress = False, True
        while progress and todo:
            progress, rest = False, []
            for t in todo:
                cands = [(c, s) for s in steps for c in (G.div(t, s),) if gh[c] is not None]
                cands.sort(key=lambda cs: (0, cs[0], cs[1]) not in _Z)
                if any(solve(t, c, s) for c, s in cands):
                    progress = any_progress = True
                else:
                    rest.append(t)
            todo = rest
        return any_progress

    def search():
        """Any pair of solved characters with product in todo."""
        known = np.array([ci for ci in range(n) if gh[ci] is not None], dtype=np.int64)
        mask = np.zeros(n, dtype=bool)
        mask[known] = True
        found = False
        for t in list(todo):
            other = ((G.DIG[t] - G.DIG[known]) % G.Q) @ G.ST
            hit = np.nonzero(mask[other] & (known > 0) & (other > 0))[0][:20]
            if any(solve(t, int(known[h]), int(other[h])) for h in hit):
                todo.remove(t)
                found = True
        return found

    def chain(ci):
        """A free root: c, c^2, ... up to a solved character c^k fixes G(c)^k."""
        A, cur = [mpc(1)], ci
        while gh[cur] is None:
            nxt = G.mul(cur, ci)
            zc, zero = triple(_Z, 0, ci, cur)
            if zero or not supp[nxt]:
                return False
            A.append(Wc(0, nxt)[0] * A[-1] / zc)
            cur = nxt
        k = len(A)
        t = root(gh[cur] / A[-1], k)
        cur = ci
        for j in range(1, k):
            gh[cur] = A[j - 1] * t ** j
            steps.append(cur)
            cur = G.mul(cur, ci)
        free.append(k)
        return True

    def layers():
        """t = c s, s the part of t on one cyclic factor, c the rest: one Galois
        orbit of triple products per Galois orbit of t."""
        rest, t_say = [], time.time()
        for num, t in enumerate(todo):
            cands = []
            for st, a in zip(G.strides, G.dig[t]):
                s_, c = a * st, t - a * st
                if a and c and gh[s_] is not None and gh[c] is not None:
                    cands.append((c, s_))
            cands.sort(key=lambda cs: (0, cs[0], cs[1]) not in _Z)
            if not any(solve(t, c, s_) for c, s_ in cands):
                rest.append(t)
            if time.time() - t_say > 300:
                say(f"resolvents at the second place: {num + 1} of {len(todo)},"
                    f" {STATS['rec']} numbers rounded")
                t_say = time.time()
        todo[:] = rest

    def device_layers():
        """layers() with one block per Galois orbit of t, level by level in the number of
        cyclic factors t lives on; returns the characters it could not solve."""
        solved = np.array([v is not None for v in gh], dtype=bool)
        known = np.nonzero(solved)[0]
        alg.zeros("GH", n)
        alg.store("GH", known, qalg.pack([gh[i] for i in known.tolist()], alg.nl))
        suppn, weight, naxes = np.array(supp, dtype=bool), np.array(G.weight), len(G.dims)
        bound3, noise3 = (n * size2[0]) ** 3, noise(0, 0, 0)
        left = []
        for w in range(1, naxes + 1):
            for m, T in tables.items():
                rep = T[:, 0].astype(np.int64)
                rows = np.nonzero((weight[rep] == w) & suppn[rep] & ~solved[rep])[0]
                if TEST_LEFT and w > 1:      # test: leave some to the general search
                    left.extend(T[rows[::TEST_LEFT]].ravel().tolist())
                    rows = np.delete(rows, np.s_[::TEST_LEFT])
                tried = np.zeros((len(rows), naxes), dtype=bool)
                while len(rows):
                    t0 = rep[rows]
                    dig = G.DIG[t0]
                    s0 = dig * G.ST[None, :]
                    c0 = t0[:, None] - s0
                    ok = (dig != 0) & (c0 != 0) & solved[s0] & solved[c0] & ~tried
                    has = ok.any(axis=1)
                    left.extend(T[rows[~has]].ravel().tolist())
                    rows, tried, ok = rows[has], tried[has], ok[has]
                    if not len(rows):
                        break
                    ax = ok.argmax(axis=1)
                    again = np.zeros(len(rows), dtype=bool)
                    for a in np.unique(ax).tolist():
                        sel = np.nonzero(ax == a)[0]
                        Tr = T[rows[sel]].astype(np.int64)
                        s_idx = G.DIG[Tr.ravel(), a].reshape(Tr.shape) * G.ST[a]
                        c_idx = Tr - s_idx
                        zero, st = alg.conj(m, [("F", c_idx), ("F", s_idx), ("F", INV[Tr])], bound3, noise3,
                                            solve=("GH", "W", Tr, c_idx, s_idx))
                        merge(st)
                        solved[Tr[~zero].ravel()] = True
                        tried[sel[zero], a] = True
                        again[sel[zero]] = True
                    rows, tried = rows[again], tried[again]
        return sorted(left, key=lambda c: (G.weight[c], c)), solved

    for st in G.strides:                     # the generators of the cyclic factors
        if supp[st] and gh[st] is None:
            chain(st)
    todo = [t for t in todo if gh[t] is None]
    if alg:
        todo, solved = device_layers()
        if todo:                             # the general search works on the lists
            for i, v in enumerate(qalg.unpack(alg.download("GH"), alg.nl)):
                if gh[i] is None and solved[i]:
                    gh[i] = v
            fh[0].load()
            Wdev.load()
        del solved
    else:
        layers()
    on_device = alg is not None and not todo         # then the device holds all of gh
    if n > 20000:
        say(f"{len(todo)} resolvents left for the general search")
    while todo:
        if propagate() or not todo:
            continue
        if search():
            continue
        for ci in todo:
            if chain(ci):
                break
        else:
            raise AssertionError("no usable chain: resolvents vanish")
        todo = [t for t in todo if gh[t] is None]
    gh = OnDevice(alg, "GH", n) if on_device else [mpc(0) if v is None else v for v in gh]
    print(f"resolvents of the base overlap: {zeros} vanish; free roots taken: {free}"
          f"  ({time.time() - t0:.0f} s)")

    # the other orbits and zeta: rho_chibar(y_o) = [rho_chi(y_0) rho_chibar(y_o)]' / rho_chi(y_0);
    # where rho_chi(y_0) = 0, use rho_chi1(y_0) rho_chi2(y_0) rho_(chi1 chi2)^-1(y_o) instead
    support = [ci for ci in range(n) if supp[ci]]
    need_idx = {o: set() for o in range(1, nf)}
    for o, bi in where.values():
        if o:
            need_idx[o].add(bi)
    need_idx = {o: sorted(v) for o, v in need_idx.items()}
    need_idx[nf - 1] = [0]

    def device_orbits():
        """_orbit_task for every label orbit and zeta_M, one after the other on the device,
        which holds the resolvents of the base orbit at both places ("F", "GH"). The
        worker processes only write the values out for it."""
        suppn = np.array(supp, dtype=bool)
        blocks = {m: T[suppn[T[:, 0]]] for m, T in tables.items()}
        nons = [ci for ci in range(n) if not supp[ci]]
        out, t_say = [], time.time()
        with kept_pool(nf - 1) as pool:
            packed = pool.imap(_pack_task, range(1, nf))
            for o in range(1, nf):
                alg.upload("FO", next(packed))
                alg.transform("FO", G.dims, -1)
                amp_o = abs(qalg.unpack(alg.extremes("FO"), alg.nl)[1])
                pair = _noise([(amp[0], raw[0]), (amp_o, raw[o])])
                trip = _noise([(amp[0], raw[0]), (amp[0], raw[0]), (amp_o, raw[o])])
                alg.zeros("GO", n)
                for m, Ts in blocks.items():
                    if len(Ts):
                        merge(alg.conj(m, [("F", Ts), ("FO", INV[Ts])], n * n * size2[0] * size2[o], pair,
                                       divide=("GO", INV[Ts], "GH", Ts))[1])
                fallbacks, T3 = 0, {}
                fo = dict(zip(nons, qalg.unpack(alg.take("FO", INV[nons]), alg.nl))) if nons else {}
                for ci in nons:              # where the resolvent of the base orbit vanishes
                    if max(abs(fo[G.pow(ci, k)]) for k in units(cord[ci])) < tol():
                        continue
                    for cj in support:
                        ck = G.div(ci, cj)
                        if supp[ck]:
                            if (cj, ck) not in T3:
                                m = lcm(cord[cj], cord[ck])
                                prs = [(G.pow(cj, k), G.pow(ck, k)) for k in units(m)]
                                third = qalg.unpack(alg.take("FO", [inv[G.mul(a, b)] for a, b in prs]), alg.nl)
                                vals, zero = conj_orbit([fh[0][a] * fh[0][b] * x for (a, b), x in zip(prs, third)],
                                                        m, (n * size2[0]) ** 2 * n * size2[o], trip)
                                for (a, b), v in zip(prs, vals):
                                    T3[a, b] = T3[b, a] = (v, zero)
                            t, zero = T3[cj, ck]
                            if not zero:
                                alg.store("GO", [inv[ci]], qalg.pack([t / (gh[cj] * gh[ck])], alg.nl))
                            fallbacks += 1
                            break
                    else:
                        raise AssertionError("cannot synchronise orbit: no usable product")
                alg.transform("GO", G.dims, 1)
                r = {"vals": [v / n for v in qalg.unpack(alg.take("GO", need_idx[o]), alg.nl)],
                     "fallbacks": fallbacks, "pid": os.getpid()}
                if o < len(okeys):
                    lo_, hi_ = (abs(v) / n for v in qalg.unpack(alg.extremes("GO"), alg.nl))
                    r["mods"] = (lo_, hi_)
                out.append(r)
                if time.time() - t_say > 300:
                    say(f"label orbits: {o} of {nf - 1} conjugated, {STATS['rec']} numbers rounded")
                    t_say = time.time()
        alg.drop("FO")
        alg.drop("GO")
        return out

    if alg:
        if not on_device:
            alg.upload("GH", qalg.pack(gh, alg.nl))
        res = device_orbits()
    else:
        _SHARED.update(G=G, fh0=fh[0], gh=gh, supp=supp, inv=inv, support=support, amp0=amp[0], raw=raw,
                       size2=size2, need_idx=need_idx)
        res = pmap(_orbit_task, range(1, nf), always=True, limit=HEAVY or WORKERS)
        for k in ("G", "fh0", "gh", "supp", "inv", "support", "need_idx"):
            _SHARED.pop(k)
    fallbacks = sum(r["fallbacks"] for r in res)
    for r in res:
        if r["pid"] != os.getpid():          # else the counts are already in STATS
            for k, v in r["stats"].items():
                STATS[k] += v
            STATS["maxdigits"] = max(STATS["maxdigits"], r["maxdigits"])
    small = {o: dict(zip(need_idx[o], r["vals"])) for o, r in zip(range(1, nf), res)}
    if alg:
        gh = None                            # the transform is in place
        alg.transform("GH", G.dims, 1)
        need0 = sorted({bi for o, bi in where.values() if o == 0})
        g0 = dict(zip(need0, (v / n for v in qalg.unpack(alg.take("GH", need0), alg.nl))))
        ends = [abs(v) / n for v in qalg.unpack(alg.extremes("GH"), alg.nl)]
    else:
        g0 = [v / n for v in G.transform(gh, 1)]
        a0 = [abs(v) for v in g0]
        ends = [min(a0), max(a0)]
    print(f"rounded {STATS['rec']} numbers in O_K ({STATS['orbits']} Galois orbits; {STATS['zeros']} more"
          f" are zero by their size), largest needs {STATS['maxdigits']:.0f} digits  ({time.time() - t0:.0f} s)")

    lo = min([ends[0]] + [r["mods"][0] for r in res[:-1]])
    hi = max([ends[1]] + [r["mods"][1] for r in res[:-1]])
    print(f"moduli of conjugated overlaps: {mp.nstr(lo, 12)} .. {mp.nstr(hi, 12)}"
          f"   eps^(3/2) = {mp.nstr(E0, 12)}")
    zs = res[-1]["vals"][0]                  # tau(zeta_M) = e(kz/M)
    kz = int(nint(M * mp.arg(zs) / (2 * pi))) % M
    assert gcd(kz, M) == 1 and abs(zs - rtM[2 * kz]) < tol(), "zeta_M not conjugated to a root of unity"
    print(f"zeta_{M} -> zeta_{M}^{kz}; orbits synchronised with {fallbacks} triple products")

    e = eps.val()
    pref = (1 / e) ** 2 / (1 / e + 1)        # conjugate of eps^2/(eps+1); times eps^(3/2): 1/sqrt(M+1)
    coef = [[None] * M for _ in range(M)]            # coef[j][i]
    for (i, j), (o, bi) in where.items():
        # ghost coefficient rho_p E_I(p)/E(0), rho_p = e_{2M}(rho2); E_I(p)/E(0) = sigma_b(y_o)
        coef[j][i] = -pref * (small[o][bi] if o else g0[bi]) * rtM[kz * rho2(i, j) % (2 * M)] / M
    if alg:
        # the same sums as _proj_task and _check_task, as matrices along an axis:
        # Y[y + M j] = Pi[y, (y + j) % M] = sum_i coef[j][i] e(kz i y / M) (+ 1/M for j = 0)
        coef[0][0] = mpc(1) / M
        rt, ii = qalg.pack(rtM, alg.nl), np.arange(M)
        at = np.outer(ii, ii)                # at[r, c] = r c; below r, c = row, column of Pi
        rr, cc = ii[:, None], ii[None, :]
        alg.upload("C", qalg.pack([coef[j][i] for j in range(M) for i in range(M)], alg.nl))
        alg.upload("E", rt[2 * ((kz * at) % M).ravel()])
        alg.axis("Y", "C", "E", 1, M)
        src = rr + M * ((cc - rr) % M)                           # where Pi[r, c] is in Y
        alg.pick("PC", "Y", src.T.ravel())                       # Pi by columns: index r + M c
        alg.pick("PR", "Y", src.ravel())                         # Pi by rows
        alg.axis("PP", "PC", "PR", 1, M)                         # Pi Pi by columns
        alg.pick("D", "Y", (((cc + rr) % M) + M * ((M - rr) % M)).ravel())   # D[y + M j] = Pi[(y + j) % M, y]
        alg.upload("R", rt[2 * (at % M).ravel()])
        alg.axis("TR", "D", "R", 1, M)                           # TR[i + M j] = tr Pi D_(i, j)
        pc, pp, tr = (qalg.unpack(alg.download(nm), alg.nl) for nm in ("PC", "PP", "TR"))
        STATS["alg"] = dict(alg.info(), **{k + "_seconds": round(v, 1) for k, v in qalg.TIMES.items()})
        alg.close()
        P = [[pc[r + M * c] for c in range(M)] for r in range(M)]
        err_sic = max(abs(abs(v) ** 2 - mpf(1) / (M + 1)) for v in tr[1:])
        idem = sqrt(sum(abs(a - b) ** 2 for a, b in zip(pp, pc)))
        herm = sqrt(sum(abs(P[r][c] - P[c][r].conjugate()) ** 2 for r in range(M) for c in range(M)))
        del pc, pp, tr
    else:
        _SHARED.update(rtM=rtM, kz=kz, coef=coef)
        P = [[None] * M for _ in range(M)]               # the projector, P[row][column]
        for j, diag in enumerate(pmap(_proj_task, range(M), always=True)):
            for y in range(M):
                P[y][(y + j) % M] = diag[y]
        _SHARED.update(P=P, cols=[[P[r][c] for r in range(M)] for c in range(M)])
        checks = pmap(_check_task, range(M), always=True)
        err_sic = max(c[0] for c in checks)
        idem, herm = sqrt(sum(c[1] for c in checks)), sqrt(sum(c[2] for c in checks))
        for k in ("coef", "P", "cols"):
            _SHARED.pop(k)
    worst = max(idem, herm, err_sic)
    print(f"|Pi^2-Pi| = {mp.nstr(idem, 3)}   |Pi-Pi^+| ="
          f" {mp.nstr(herm, 3)}   max | |tr Pi D_p|^2 - 1/(M+1) | ="
          f" {mp.nstr(err_sic, 3)}")
    total = time.time() - t0
    print(f"total {total:.0f} s (special values {t_values:.0f} s)")
    os.makedirs("out", exist_ok=True)
    col = max(range(M), key=lambda c: abs(P[c][c]))
    vec = [P[r][col] / sqrt(P[col][col].real) for r in range(M)]
    keep = max(15, min(mp.dps - 8, int(-mp.log10(worst + mpf(10) ** (-2 * mp.dps))) - 2))   # digits that hold
    with open(f"out/sic_{M}.json", "w") as fh_out:
        json.dump({"d": M, "K": f"Q(sqrt{D0})", "ray_class_group_order": n, "narrow_class_number": hplus,
                   "special_values": STATS["E"], "digits_working": mp.dps,
                   "digits_needed_for_rounding": round(STATS["maxdigits"], 1),
                   "numbers_rounded": STATS["rec"], "zero_by_size": STATS["zeros"], "label_orbits": len(orbits),
                   "vanishing_resolvents": zeros,
                   "defect": float(worst), "seconds": round(total, 1), "seconds_values": round(t_values, 1),
                   "workers": WORKERS, "gpu": STATS.get("gpu"), "gpu_algebra": STATS.get("alg"),
                   "fiducial": [[mp.nstr(v.real, keep), mp.nstr(v.imag, keep)] for v in vec]},
                  fh_out, indent=1)
    return worst < tol()


if __name__ == "__main__":
    for attempt in range(4):
        try:
            code = 0 if main() else 1
        except NeedDigits as err:
            DIGITS = max(mp.dps + 10, getattr(err, "digits", 0))
            print(f"rounding not unique at {mp.dps} digits ({err}); retrying with {DIGITS}", flush=True)
            for cache in (_EV, _LAT, _CYC, _PP):
                cache.clear()
            STATS.update(E=0, rec=0, maxdigits=0, orbits=0, zeros=0)
            continue
        finally:
            for server in _OPEN:
                server.close()
            _OPEN.clear()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)       # not sys.exit: freeing tens of GB of small objects one by one takes minutes
    sys.exit(2)
