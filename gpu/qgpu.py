"""Python side of the GPU path for the Faddeev integrals (see logphi.h).

    lib = Lib("gpu")              # or "cpu": the same arithmetic on CPU threads
    items = pack_items(pairs)     # pairs of mpmath (y, b)
    res = lib.logphi(items)       # numpy records: re, im, lost

Numbers cross the boundary as (sign, exponent, NL limbs of 32 bits), value
sign * (limbs / 2^(32 NL)) * 2^exponent.
"""
import ctypes
import math
import multiprocessing
import os
import subprocess
import time

import numpy as np
from mpmath import mp, mpf, mpc, exp

HERE = os.path.dirname(os.path.abspath(__file__))
NFACT = 192         # as mpgpu.h
GUARD = 48          # as _log_phi in qdl.py
SPARE = 24          # bits kept for the truncating arithmetic of mpgpu.h


# Flags of the OpenMP target build for clang. Measured with clang 23 on one kind of GPU: with
# no flag beyond --offload-arch, and with -fopenmp-cuda-mode alone, the integral kernel
# stops with a memory access fault on the device; with the two -fopenmp-assume flags it
# runs, and with all three it runs fastest.
OFFLOAD = ("--offload-arch=native -fopenmp-cuda-mode -fopenmp-assume-no-thread-state"
           " -fopenmp-assume-no-nested-parallelism")


def limbs_for(prec=None):
    """Limbs for the working precision of qdl._log_phi (mp.prec + guard) plus the spare bits."""
    bits = (prec or mp.prec) + GUARD + SPARE
    nl = -(-bits // 32)
    return nl + (nl & 1)


def dtypes(nl):
    f = np.dtype([("s", "<i4"), ("e", "<i4"), ("m", "<u4", (nl,))])
    const = np.dtype([("ln2", f), ("halfpi", f), ("twopi", f), ("invfact", f, (NFACT,)),
                      ("texp", "<i4"), ("tsin", "<i4"), ("ninv", "<i4"), ("pad", "<i4")])
    item = np.dtype([("y", f), ("b", f), ("L", "<f8"), ("h", "<f8"),
                     ("n", "<i4"), ("k1", "<i4"), ("k2", "<i4"), ("pad", "<i4")])
    res = np.dtype([("re", f), ("im", f), ("lost", "<i4"), ("pad", "<i4")])
    return f, const, item, res


def to_rec(x, nl):
    """mpmath real -> (s, e, limbs as bytes), truncated to 32 nl bits."""
    sign, man, exp, bc = mpf(x)._mpf_
    if not man:
        return 0, 0, bytes(4 * nl)
    bits = 32 * nl
    m = man << (bits - bc) if bc <= bits else man >> (bc - bits)
    return (-1 if sign else 1), exp + bc, m.to_bytes(4 * nl, "little")


def from_rec(rec, nl):
    s = int(rec["s"])
    if s == 0:
        return mpf(0)
    man = int.from_bytes(rec["m"].tobytes(), "little")
    return mpf((-man if s < 0 else man, int(rec["e"]) - 32 * nl))


def fill(arr, values, nl):
    """Write mpmath reals into an array of the number records."""
    raw = arr.view(np.uint8).reshape(len(arr), 8 + 4 * nl)
    for i, x in enumerate(values):
        s, e, m = to_rec(x, nl)
        arr["s"][i] = s
        arr["e"][i] = e
        raw[i, 8:] = np.frombuffer(m, dtype=np.uint8)


def constants(nl):
    f, const, _, _ = dtypes(nl)
    bits = 32 * nl
    c = np.zeros(1, dtype=const)
    with mp.workprec(bits + 64):
        vals = [mp.ln2, mp.pi / 2, 2 * mp.pi] + [1 / mp.factorial(j) for j in range(NFACT)]
        flat = np.zeros(len(vals), dtype=f)
        fill(flat, vals, nl)
    c["ln2"][0], c["halfpi"][0], c["twopi"][0] = flat[0], flat[1], flat[2]
    c["invfact"][0] = flat[3:]
    target = bits + 12
    # exp: |r| <= ln2 / 2^9; the term r^t / t! must drop below 2^-target
    t = 1
    while t * (9 - math.log2(math.log(2))) + math.lgamma(t + 1) / math.log(2) < target:
        t += 1
    # sin, cos: |r| <= pi / 2^10
    u = 1
    while 2 * u * (10 - math.log2(math.pi)) + math.lgamma(2 * u + 1) / math.log(2) < target:
        u += 1
    assert t < NFACT and 2 * u + 1 < NFACT, (t, u)
    c["texp"], c["tsin"] = t, u
    k = 0
    while 50 * 2 ** k < bits + 8:
        k += 1
    c["ninv"] = k
    return c


_LCACHE = {}


def line(fb, L0):
    """Height of the integration line: middle of the widest gap between poles near L0."""
    key = (fb, int(math.floor(math.log(L0) / 0.03)))
    L = _LCACHE.get(key)
    if L is None:
        L0 = math.exp(0.03 * (key[1] + 0.5))
        hs = sorted([math.pi * k / fb for k in range(1, int(3 * L0 * fb / math.pi) + 2)] +
                    [math.pi * k * fb for k in range(1, int(3 * L0 / fb / math.pi) + 2)])
        gaps = [(hs[i + 1] - hs[i], (hs[i + 1] + hs[i]) / 2) for i in range(len(hs) - 1)
                if 0.8 * L0 <= (hs[i + 1] + hs[i]) / 2 <= 1.25 * L0]
        L = max(gaps)[1] if gaps else hs[0] / 2
        if len(_LCACHE) < 200000:
            _LCACHE[key] = L
    return L


def plan(fy, fb, need):
    """(L, h, n, k1, k2) for one integral, from doubles: any line in a pole gap is exact."""
    bb = fb + 1 / fb
    rate = bb - 2 * abs(fy)
    L = line(fb, need / (2 * math.sqrt(rate * bb)))
    h = 2 * math.pi * L / need
    n = int(need / rate / h) + 2
    k1 = int(math.ceil(2 * L * fb / math.pi)) - 1          # poles i pi k / b below 2L
    k2 = int(math.ceil(2 * L / (fb * math.pi))) - 1        # poles i pi k b
    return L, h, n, max(k1, 0), max(k2, 0)


def need_now():
    return mp.dps * 2.302585092994046 + 22


def pack_items(pairs, nl, need=None):
    """Records for the integrals log phi_b(iy), pairs = [(y, b), ...] (mpmath reals)."""
    _, _, item, _ = dtypes(nl)
    need = need or need_now()
    arr = np.zeros(len(pairs), dtype=item)
    ys = np.zeros(len(pairs), dtype=item["y"])
    bs = np.zeros(len(pairs), dtype=item["b"])
    fill(ys, [p[0] for p in pairs], nl)
    fill(bs, [p[1] for p in pairs], nl)
    arr["y"], arr["b"] = ys, bs
    for i, (y, b) in enumerate(pairs):
        arr["L"][i], arr["h"][i], arr["n"][i], arr["k1"][i], arr["k2"][i] = plan(float(y), float(b), need)
    return arr


def compiler(kind):
    """The compiler of a build: HIP, OpenMP target offload, or CPU threads."""
    if kind == "gpu":
        return os.environ.get("HIPCC", "hipcc")
    if kind == "omp":
        return os.environ.get("OMPCXX", "clang++")
    if kind == "cpu":
        return os.environ.get("CXX", "g++")
    raise SystemExit(f"QG_KIND={kind!r}: expected gpu (HIP), omp (OpenMP target offload) or cpu")


def _missing(kind):
    return (f"--gpus needs the compiler {compiler(kind)!r} for the {kind!r} build of the kernels, and it was not"
            " found. Without --gpus everything runs on the CPU and nothing is compiled. Otherwise set QG_KIND to"
            " gpu (HIP; HIPCC), omp (OpenMP target offload; OMPCXX, QG_OFFLOAD) or cpu (threads; CXX).")


def check_compiler():
    """Stop now if the kernels cannot be compiled, not after hours of exact arithmetic."""
    import glob
    import shutil
    kind = os.environ.get("QG_KIND", "gpu")
    if shutil.which(compiler(kind)) is None and not glob.glob(os.path.join(HERE, "build", f"libqg_{kind}_*.so")):
        raise SystemExit(_missing(kind))


def run_compiler(cmd, kind):
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        raise SystemExit(_missing(kind)) from None


def build(kind, nl, force=False):
    """Compile the library for nl limbs if it is not there; returns its path."""
    path = os.path.join(HERE, "build", f"libqg_{kind}_{nl}.so")
    srcs = [os.path.join(HERE, n) for n in ("qg.cpp", "logphi.h", "mpgpu.h", "mpcore.h")]
    if not force and os.path.exists(path) and all(os.path.getmtime(path) >= os.path.getmtime(s) for s in srcs):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    if kind == "gpu":
        cmd = [compiler(kind), "-O3", "-fPIC", "-shared", f"-DNL={nl}", srcs[0], "-o", tmp]
    elif kind == "omp":
        # OpenMP target offload. QG_OFFLOAD holds the flags that name the device for the
        # compiler at hand, e.g. "--offload-arch=native",
        # "-fopenmp-targets=nvptx64-nvidia-cuda" (clang, NVIDIA), "-foffload=nvptx-none" (gcc)
        flags = os.environ.get("QG_OFFLOAD", OFFLOAD).split()
        cmd = [compiler(kind), "-O3", "-fopenmp", *flags, "-fPIC", "-shared",
               "-DQG_OMPT", f"-DNL={nl}", srcs[0], "-o", tmp]
    else:
        cmd = [compiler(kind), "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared",
               f"-DNL={nl}", srcs[0], "-o", tmp]
    run_compiler(cmd, kind)
    os.replace(tmp, path)
    return path


class Lib:
    def __init__(self, kind="gpu", nl=None, device=0):
        self.nl = nl or limbs_for()
        self.kind = kind
        self.f, self.const, self.item, self.res = dtypes(self.nl)
        self.lib = ctypes.CDLL(build(kind, self.nl))
        sizes = (ctypes.c_int * 4)()
        self.lib.qg_sizes(sizes)
        assert self.lib.qg_nl() == self.nl
        assert list(sizes) == [d.itemsize for d in (self.f, self.const, self.item, self.res)], list(sizes)
        self.c = constants(self.nl)
        rc = self.lib.qg_init(self.c.ctypes.data_as(ctypes.c_void_p), device)
        if rc < 0:
            raise RuntimeError(f"qg_init failed: {rc}")
        self.devices = rc

    def logphi(self, items, block=64):
        """Results in the order of the items; the kernel gets them sorted by cost."""
        order = np.argsort(items["n"] + items["k1"] + items["k2"], kind="stable")
        src = np.ascontiguousarray(items[order])
        out = np.zeros(len(items), dtype=self.res)
        rc = self.lib.qg_logphi(len(items), src.ctypes.data_as(ctypes.c_void_p),
                                out.ctypes.data_as(ctypes.c_void_p), block)
        if rc:
            raise RuntimeError(f"qg_logphi failed: {rc}")
        res = np.zeros(len(items), dtype=self.res)
        res[order] = out
        return res

    def sums(self, res, group, ngroups):
        """Sum of the results per group, on the host: (re, im, worst lost)."""
        res = np.ascontiguousarray(res)
        group = np.ascontiguousarray(group, dtype=np.int32)
        sre = np.zeros(ngroups, dtype=self.f)
        sim = np.zeros(ngroups, dtype=self.f)
        worst = np.zeros(ngroups, dtype=np.int32)
        p = lambda a: a.ctypes.data_as(ctypes.c_void_p)
        self.lib.qg_sum(len(res), p(res), p(group), ngroups, p(sre), p(sim), p(worst))
        return sre, sim, worst

    def op(self, op, a, b):
        """One operation on arrays of numbers (for the tests)."""
        xa = np.zeros(len(a), dtype=self.f)
        xb = np.zeros(len(a), dtype=self.f)
        fill(xa, a, self.nl)
        fill(xb, b, self.nl)
        out = np.zeros(len(a), dtype=self.f)
        p = lambda v: v.ctypes.data_as(ctypes.c_void_p)
        rc = self.lib.qg_op(op, len(a), p(xa), p(xb), p(out))
        if rc:
            raise RuntimeError(f"qg_op failed: {rc}")
        return out

    def muladd(self, a, b, reps):
        """acc <- acc * b + a, reps times, on arrays of number records; seconds of the call."""
        out = np.zeros(len(a), dtype=self.f)
        p = lambda v: v.ctypes.data_as(ctypes.c_void_p)
        t = time.perf_counter()
        rc = self.lib.qg_muladd(len(a), reps, p(a), p(b), p(out))
        dt = time.perf_counter() - t
        if rc:
            raise RuntimeError(f"qg_muladd failed: {rc}")
        return out, dt

    def value(self, rec):
        return from_rec(rec, self.nl)

    def complex(self, re, im):
        return mpc(from_rec(re, self.nl), from_rec(im, self.nl))


def _serve(device, nl, dps, inq, outq):
    try:
        mp.dps = dps
        if os.environ.get("QG_KIND") == "omp":        # no silent fall-back to the host
            os.environ.setdefault("OMP_TARGET_OFFLOAD", "MANDATORY")
        lib = Lib(os.environ.get("QG_KIND", "gpu"), nl, device=device)
        force = int(os.environ.get("QG_TEST_FALLBACK", "0"))
        outq.put(("ready", device, 0.0, 0))
        while True:
            job = inq.get()
            if job is None:
                break
            tag, items, group, pre = job
            t = time.perf_counter()
            res = lib.logphi(items)
            dt = time.perf_counter() - t
            sre, sim, worst = lib.sums(res, group, len(pre) if pre is not None else int(group.max()) + 1)
            if pre is None:
                outq.put((tag, (sre, sim, worst), dt, len(items)))
            else:
                # a value whose integrals lost too many bits is left to the caller (None);
                # QG_TEST_FALLBACK=k leaves every k-th value to it, to test that path
                vals = [p * exp(lib.complex(sre[g], sim[g]))
                        if worst[g] + 24 <= GUARD and not (force and g % force == 0) else None
                        for g, p in enumerate(pre)]
                outq.put((tag, vals, dt, len(items)))
    except BaseException as err:                      # the caller must not wait for ever
        outq.put(("error", f"device {device}: {err!r}", 0.0, 0))
        raise


class GpuPool:
    """One process per GPU. submit(tag, items, group, pre): the integrals `items`,
    item k belonging to value group[k]; the result (tag, values, kernel seconds,
    integrals) has values[g] = pre[g] * exp(sum of the integrals of g)."""

    def __init__(self, devices, nl=None):
        self.nl = nl or limbs_for()
        build(os.environ.get("QG_KIND", "gpu"), self.nl)      # once, before the processes start
        ctx = multiprocessing.get_context("fork")
        self.inq, self.outq = ctx.Queue(), ctx.Queue()
        self.procs = [ctx.Process(target=_serve, args=(d, self.nl, mp.dps, self.inq, self.outq), daemon=True)
                      for d in devices]
        for p in self.procs:
            p.start()
        for _ in self.procs:
            msg = self.outq.get()
            if msg[0] != "ready":
                raise RuntimeError(msg[1])
        self.pending = 0
        self.kernel_seconds = 0.0
        self.integrals = 0

    def submit(self, tag, items, group, pre=None):
        self.inq.put((tag, items, np.ascontiguousarray(group, dtype=np.int32), pre))
        self.pending += 1

    def result(self):
        msg = self.outq.get()
        if msg[0] == "error":
            raise RuntimeError(msg[1])
        self.pending -= 1
        self.kernel_seconds += msg[2]
        self.integrals += msg[3]
        return msg[0], msg[1]

    def close(self):
        for _ in self.procs:
            self.inq.put(None)
        for p in self.procs:
            p.join(timeout=30)
