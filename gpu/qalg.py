"""Python side of qa.cpp: the algebra after the special values on arrays that stay on
the device.

    alg = start(hooks)                      # a process that owns the device
    alg.upload("F", pack(values, alg.nl))   # complex records
    alg.transform("F", dims, -1)            # group Fourier transform, in place
    zero, stats = alg.conj(m, [("F", ia), ("F", ib)], bound, size, scatter=("W", it))
    values = unpack(alg.download("W"), alg.nl)

The process that calls start() never touches the device itself, so it can go on
forking worker processes. `hooks` carries what the server needs from resolvent.py:
cyclotomic(m), prime_powers(m), reduced(e, D0), D0, NeedDigits.

QG_KIND chooses the build: gpu (HIP, default), omp (OpenMP target offload), cpu.
"""
import ctypes
import gc
import math
import multiprocessing
import os
import struct
import time
import traceback

import numpy as np
from mpmath import mp, mpf, mpc, sqrt, log, ceil
from mpmath.libmp import from_man_exp, fzero

import qgpu


TIMES = {"pack": 0.0, "unpack": 0.0, "calls": 0.0}     # seconds spent in this process


def kind():
    return os.environ.get("QG_KIND", "gpu")


def cdtype(nl):
    f = qgpu.dtypes(nl)[0]
    return np.dtype([("re", f), ("im", f)])


def rdtype(nl):
    f, fw = qgpu.dtypes(nl)[0], qgpu.dtypes(3 * nl)[0]
    return np.dtype([("KA", f), ("KB", f), ("acc", f), ("bound", f), ("imtol", f),
                     ("U0", fw), ("T0", fw), ("U1", fw), ("T1", fw)])


def pack(vals, nl):
    """mpmath numbers (complex or real) -> complex records, truncated to 32 nl bits."""
    t_start = time.perf_counter()
    nb, bits = 4 * nl, 32 * nl
    rs = 8 + nb
    buf = bytearray(len(vals) * 2 * rs)
    put = struct.Struct("<ii").pack_into
    off = 0
    for v in vals:
        parts = v._mpc_ if hasattr(v, "_mpc_") else ((v if hasattr(v, "_mpf_") else mpf(v))._mpf_, fzero)
        for sign, man, exp, bc in parts:
            if man:
                m = man << (bits - bc) if bc <= bits else man >> (bc - bits)
                put(buf, off, -1 if sign else 1, exp + bc)
                buf[off + 8:off + rs] = m.to_bytes(nb, "little")
            off += rs
    TIMES["pack"] += time.perf_counter() - t_start
    return np.frombuffer(buf, dtype=cdtype(nl))


def unpack(recs, nl, prec=None):
    """Complex records -> list of mpmath mpc at the working precision."""
    t_start = time.perf_counter()
    prec = prec or mp.prec
    nb, bits = 4 * nl, 32 * nl
    rs = 8 + nb
    raw = np.ascontiguousarray(recs).view(np.uint8).tobytes()
    get = struct.Struct("<ii").unpack_from
    make, frm = mp.make_mpc, int.from_bytes
    out = []
    off = 0
    for _ in range(len(recs)):
        pair = []
        for _ in (0, 1):
            s, e = get(raw, off)
            if s == 0:
                pair.append(fzero)
            else:
                man = frm(raw[off + 8:off + rs], "little")
                pair.append(from_man_exp(-man if s < 0 else man, e - bits, prec, "n"))
            off += rs
        out.append(make((pair[0], pair[1])))
    TIMES["unpack"] += time.perf_counter() - t_start
    return out


def build(knd, nl):
    """Compile libqa for nl limbs if it is not there; returns its path."""
    here = qgpu.HERE
    path = os.path.join(here, "build", f"libqa_{knd}_{nl}.so")
    srcs = [os.path.join(here, n) for n in ("qa.cpp", "mpgpu.h", "mpcore.h")]
    if os.path.exists(path) and all(os.path.getmtime(path) >= os.path.getmtime(s) for s in srcs):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    if knd == "gpu":
        cmd = [qgpu.compiler(knd), "-O3", "-fPIC", "-shared", f"-DNL={nl}", srcs[0], "-o", tmp]
    elif knd == "omp":
        flags = os.environ.get("QG_OFFLOAD", qgpu.OFFLOAD).split()
        cmd = [qgpu.compiler(knd), "-O3", "-fopenmp", *flags, "-fPIC", "-shared",
               "-DQG_OMPT", f"-DNL={nl}", srcs[0], "-o", tmp]
    else:
        cmd = [qgpu.compiler(knd), "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared",
               f"-DNL={nl}", srcs[0], "-o", tmp]
    qgpu.run_compiler(cmd, knd)
    os.replace(tmp, path)
    return path


class Core:
    """Runs in the server process: named arrays on the device and the operations on them."""

    def __init__(self, knd, nl, device, hooks):
        self.nl, self.hooks = nl, hooks
        self.f = qgpu.dtypes(nl)[0]
        self.c = cdtype(nl)
        self.r = rdtype(nl)
        lib = ctypes.CDLL(build(knd, nl))
        L, P, I = ctypes.c_long, ctypes.c_void_p, ctypes.c_int
        for name, args in (("qa_init", [P, I]), ("qa_sizes", [P]), ("qa_alloc", [L]), ("qa_free", [L]),
                           ("qa_put", [L, L, P, L]), ("qa_get", [L, L, P, L]),
                           ("qa_axis", [L, L, L, L, L, I]), ("qa_prod", [L] * 8), ("qa_exps", [L] * 3),
                           ("qa_round", [L] * 7), ("qa_solve", [L] * 9), ("qa_divide", [L] * 8),
                           ("qa_scatter", [L] * 4), ("qa_gather", [L] * 4), ("qa_zero", [L, L])):
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = L if name == "qa_alloc" else I
        self.lib = lib
        sizes = (ctypes.c_int * 6)()
        lib.qa_sizes(sizes)
        want = [self.f.itemsize, self.c.itemsize, self.r.itemsize, qgpu.dtypes(nl)[1].itemsize, nl, 3 * nl]
        assert list(sizes) == want, (list(sizes), want)
        self.consts = qgpu.constants(nl)
        rc = lib.qa_init(self.consts.ctypes.data_as(P), device)
        if rc < 0:
            raise RuntimeError(f"qa_init failed: {rc}")
        self.arr, self.mats = {}, {}
        self.kernel_seconds = 0.0
        self.calls = 0

    # ---- memory
    def _alloc(self, nbytes):
        h = self.lib.qa_alloc(nbytes)
        if h < 0:
            raise RuntimeError(f"device allocation of {nbytes} bytes failed: {h}")
        return h

    def _up(self, a):
        a = np.ascontiguousarray(a)
        h = self._alloc(a.nbytes)
        self._ck(self.lib.qa_put(h, 0, a.ctypes.data_as(ctypes.c_void_p), a.nbytes), "put")
        return h

    def _down(self, h, count, dtype):
        out = np.empty(count, dtype=dtype)
        self._ck(self.lib.qa_get(h, 0, out.ctypes.data_as(ctypes.c_void_p), out.nbytes), "get")
        return out

    def _ck(self, rc, what):
        if rc:
            raise RuntimeError(f"{what} failed: {rc}")

    def _run(self, fn, *args):
        t = time.perf_counter()
        rc = fn(*args)
        self.kernel_seconds += time.perf_counter() - t
        self.calls += 1
        self._ck(rc, fn.__name__)

    def _free(self, *hs):
        for h in hs:
            self.lib.qa_free(h)

    # ---- named arrays
    def upload(self, name, recs):
        self.drop(name)
        self.arr[name] = (self._up(recs), len(recs))

    def zeros(self, name, count):
        self.drop(name)
        h = self._alloc(count * self.c.itemsize)
        self._run(self.lib.qa_zero, h, count)
        self.arr[name] = (h, count)

    def drop(self, name):
        if name in self.arr:
            self._free(self.arr.pop(name)[0])

    def download(self, name):
        h, count = self.arr[name]
        return self._down(h, count, self.c)

    def take(self, name, idx):
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        hi, hd = self._up(idx), self._alloc(len(idx) * self.c.itemsize)
        self._run(self.lib.qa_gather, hd, self.arr[name][0], hi, len(idx))
        out = self._down(hd, len(idx), self.c)
        self._free(hi, hd)
        return out

    def store(self, name, idx, recs):
        idx = np.ascontiguousarray(idx, dtype=np.int32)
        hi, hs = self._up(idx), self._up(recs)
        self._run(self.lib.qa_scatter, self.arr[name][0], hi, hs, len(idx))
        self._free(hi, hs)

    def pick(self, dst, src, idx):
        """dst = src[idx], a new array."""
        idx = np.ascontiguousarray(idx, dtype=np.int32).ravel()
        hi, hd = self._up(idx), self._alloc(len(idx) * self.c.itemsize)
        self._run(self.lib.qa_gather, hd, self.arr[src][0], hi, len(idx))
        self._free(hi)
        self.drop(dst)
        self.arr[dst] = (hd, len(idx))

    def axis(self, dst, src, mat, st, q):
        """dst = the q x q matrix in the array `mat` (rows first) applied along the axis of
        stride st and length q of src: a new array."""
        h, count = self.arr[src]
        hm, cm = self.arr[mat]
        assert cm == q * q and dst not in (src, mat)
        hd = self._alloc(count * self.c.itemsize)
        self._run(self.lib.qa_axis, h, hd, count, hm, st, q)
        self.drop(dst)
        self.arr[dst] = (hd, count)

    def exponents(self, name):
        """Binary exponent of the larger part of every element (|part| < 2^e)."""
        h, count = self.arr[name]
        he = self._alloc(4 * count)
        self._run(self.lib.qa_exps, h, he, count)
        out = self._down(he, count, np.int32)
        self._free(he)
        return out

    def extremes(self, name):
        """The elements of smallest and of largest modulus, as far as 64 bits of each part
        tell them apart (two records)."""
        a = self.download(name)
        parts = []
        for p in ("re", "im"):
            m = a[p]["m"]
            man = m[:, self.nl - 1].astype(np.float64) * 2.0 ** -32 + m[:, self.nl - 2].astype(np.float64) * 2.0 ** -64
            parts.append((man, np.where(a[p]["s"] != 0, a[p]["e"], -(1 << 30)).astype(np.int64)))
        e = np.maximum(parts[0][1], parts[1][1])
        pick = []
        for ref, best in ((int(e.min()), np.argmin), (int(e.max()), np.argmax)):
            key = np.hypot(*(np.ldexp(man, np.clip(ex - ref, -2000, 1000).astype(np.int32)) for man, ex in parts))
            pick.append(int(best(key)))
        return a[pick]

    def info(self):
        return {"kernel_seconds": round(self.kernel_seconds, 2), "calls": self.calls, "limbs": self.nl}

    # ---- matrices
    def _matrix(self, key, rows):
        """A square complex matrix on the device, kept under key; rows() gives mpmath numbers."""
        if key not in self.mats:
            flat = [x for row in rows() for x in row]
            self.mats[key] = self._up(pack(flat, self.nl))
        return self.mats[key]

    def _dft(self, q, sign):
        def rows():
            with mp.workprec(32 * self.nl + 32):
                w = [mp.expjpi(mpf(2 * sign * j) / q) for j in range(q)]
            return [[w[(t * y) % q] for y in range(q)] for t in range(q)]
        return self._matrix(("dft", q, sign), rows)

    def transform(self, name, dims, sign):
        """out[c] = sum_b e(sign <c, b>) in[b] on prod Z/dims[i] (first axis fastest), in place."""
        h, count = self.arr[name]
        tmp = self._alloc(count * self.c.itemsize)
        st = 1
        for q in dims:
            self._run(self.lib.qa_axis, h, tmp, count, self._dft(q, sign), st, q)
            h, tmp = tmp, h
            st *= q
        self.arr[name] = (h, count)
        self._free(tmp)

    # ---- conjugation of products of resolvents
    def _rconst(self, amax, bound, size):
        """Constants of the rounding kernel for coordinates of size <= amax * size whose
        conjugates are at most amax * bound: okround.recognise with one accuracy and one
        bound for the whole batch (the largest, so every element the per-coordinate test
        accepts is accepted, and it is unique if the same test as there is decisive)."""
        hk = self.hooks
        scale = max(mpf(1), amax * size)
        B = amax * bound
        tiny = mpf(10) ** (-mp.dps + 8)
        acc = scale * tiny
        with mp.workdps(3 * mp.dps):
            e = int(ceil(log(B / acc, 2)))
            u, t, det, shortest, _, _, S = hk.reduced(e, hk.D0)
            if shortest <= 2 * sqrt(mpf(5)) * B:
                raise hk.NeedDigits(f"accuracy {mp.nstr(acc, 3)} with bound {mp.nstr(B, 3)} is not decisive")
            KA, KB = S * t[1] / det, -S * u[1] / det
        with mp.workprec(96 * self.nl + 64):
            r = sqrt(mpf(hk.D0))
            w, wc = ((1 + r) / 2, (1 - r) / 2) if hk.D0 % 4 == 1 else (r, -r)
            wide = [u[2] + u[3] * w, t[2] + t[3] * w, u[2] + u[3] * wc, t[2] + t[3] * wc]
            rec = np.zeros(1, dtype=self.r)          # fill() rounds to the current precision: stay inside
            for names, vals, nl in ((("KA", "KB", "acc", "bound", "imtol"), (KA, KB, acc, B, scale * tiny), self.nl),
                                    (("U0", "T0", "U1", "T1"), wide, 3 * self.nl)):
                tmp = np.zeros(len(vals), dtype=qgpu.dtypes(nl)[0])
                qgpu.fill(tmp, vals, nl)
                for k, nm in enumerate(names):
                    rec[nm][0] = tmp[k]
        return rec

    def conj(self, m, factors, bound, size, scatter=None, solve=None, divide=None):
        """The products prod_f A_f[idx_f[i]], i = block * phi(m) + position, are the values of
        elements of O_K (x) Z[zeta_m] at the embeddings zeta -> e(k/m) (one element per block,
        positions as cyclotomic(m)). Replaces them by the values at the other real place of K
        (as conj_orbit in resolvent.py) and then
            scatter=(name, idx):                 name[idx[i]] = value i
            solve=(gh, w, it, ic, is):           gh[it[i]] = w[it[i]] gh[ic[i]] gh[is[i]] / value i
            divide=(name, id, g, ig):            name[id[i]] = value i / g[ig[i]]
        the last two only in the blocks that are not zero. Returns which blocks are zero, and
        the counts that conj_orbit keeps."""
        hk, lib = self.hooks, self.lib
        ks, pos, dims, tabs, amp = hk.cyclotomic(m)
        qs = hk.prime_powers(m)
        phi = len(ks)
        idx = [np.ascontiguousarray(ix, dtype=np.int32).ravel() for _, ix in factors]
        count = len(idx[0])
        nblock = count // phi
        assert count == nblock * phi and all(len(ix) == count for ix in idx)
        hi = [self._up(ix) for ix in idx]
        ha = [self.arr[name][0] for name, _ in factors]
        hV, hT = self._alloc(count * self.c.itemsize), self._alloc(count * self.c.itemsize)
        temps = hi + [hV, hT]
        try:
            self._run(lib.qa_prod, hV, count, ha[0], hi[0], ha[1], hi[1],
                      ha[2] if len(ha) > 2 else -1, hi[2] if len(ha) > 2 else -1)
            # zero without rounding: a coordinate c != 0 in O_K with |c'| <= B has |c| >= 1/B
            hE = self._alloc(4 * count)
            temps.append(hE)
            self._run(lib.qa_exps, hV, hE, count)
            emax = self._down(hE, count, np.int32).reshape(nblock, phi).max(axis=1).astype(np.int64)
            amax = max(amp)
            tiny = mpf(10) ** (-mp.dps + 8)
            thr = mpf(0.5) / (amax * amax * bound) - size * tiny
            if thr > 0:
                skip = emax + 1 <= math.floor(float(mp.log(thr, 2)))     # 2 max(|re|, |im|) < 2^(emax + 1)
            else:
                skip = np.zeros(nblock, dtype=bool)
            hMask = self._up(skip.astype(np.int8))
            temps.append(hMask)
            nround = int(nblock - skip.sum())
            nonzero = np.zeros(nblock, dtype=bool)
            if nround:
                strides = [math.prod(dims[a + 1:]) for a in range(len(dims))]
                for axis, t in enumerate(tabs):
                    hm = self._matrix(("coord", qs[axis]), lambda t=t: [[hk.from_gm(x) for x in row] for row in t[1]])
                    self._run(lib.qa_axis, hV, hT, count, hm, strides[axis], dims[axis])
                    hV, hT = hT, hV
                hK = self._up(self._rconst(amax, bound, size))
                hF = self._alloc(4 * count)
                temps += [hK, hF]
                self._run(lib.qa_round, hV, hT, hF, hMask, count, phi, hK)
                hV, hT = hT, hV
                flags = self._down(hF, count, np.int32).reshape(nblock, phi)
                if (flags & 6).any():
                    raise hk.NeedDigits(f"{int(((flags & 2) != 0).sum())} coordinates not recognised,"
                                        f" {int(((flags & 4) != 0).sum())} not real (order {m})")
                nonzero = (flags & 1).any(axis=1)
                for axis, t in enumerate(tabs):
                    hm = self._matrix(("value", qs[axis]), lambda t=t: [[hk.from_gm(x) for x in row] for row in t[2]])
                    self._run(lib.qa_axis, hV, hT, count, hm, strides[axis], dims[axis])
                    hV, hT = hT, hV
            else:
                self._run(lib.qa_zero, hV, count)
            zero = ~nonzero
            stats = {"rec": nround * phi, "zeros": (nblock - nround) * phi, "orbits": nblock,
                     "maxdigits": float(mp.log10(max(1, amax * size) * amax * bound)) + 9}
            if scatter:
                name, ix = scatter
                hx = self._up(np.ascontiguousarray(ix, dtype=np.int32).ravel())
                temps.append(hx)
                self._run(lib.qa_scatter, self.arr[name][0], hx, hV, count)
            if solve or divide:
                hZ = self._up(zero.astype(np.int8))
                temps.append(hZ)
                extra = [self._up(np.ascontiguousarray(ix, dtype=np.int32).ravel())
                         for ix in (solve[2:] if solve else (divide[1], divide[3]))]
                temps += extra
                if solve:
                    self._run(lib.qa_solve, self.arr[solve[0]][0], self.arr[solve[1]][0], extra[0], extra[1],
                              extra[2], hV, hZ, count, phi)
                else:
                    self._run(lib.qa_divide, self.arr[divide[0]][0], extra[0], hV, self.arr[divide[2]][0],
                              extra[1], hZ, count, phi)
            return zero, stats
        finally:
            self._free(*temps)


def _serve(conn, knd, nl, device, hooks):
    try:
        if knd == "omp":                              # no silent fall-back to the host
            os.environ.setdefault("OMP_TARGET_OFFLOAD", "MANDATORY")
        core = Core(knd, nl, device, hooks)
        conn.send(("ok", None))
    except BaseException:
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        msg = conn.recv()
        if msg is None:
            break
        name, args, kw = msg
        try:
            conn.send(("ok", getattr(core, name)(*args, **kw)))
        except hooks.NeedDigits as err:
            conn.send(("need", str(err)))
        except BaseException:
            conn.send(("err", traceback.format_exc()))


class Proxy:
    """The operations of Core, run in a process of their own."""

    def __init__(self, knd, nl, device, hooks):
        self.nl, self.hooks = nl, hooks
        build(knd, nl)                                # once, before the process starts
        ctx = multiprocessing.get_context("fork")
        self.conn, child = ctx.Pipe()
        gc.freeze()                                   # the server must not copy this process's heap
        try:
            self.proc = ctx.Process(target=_serve, args=(child, knd, nl, device, hooks), daemon=True)
            self.proc.start()
        finally:
            gc.unfreeze()
        child.close()
        self._reply()

    def _reply(self):
        tag, val = self.conn.recv()
        if tag == "need":
            raise self.hooks.NeedDigits(val)
        if tag == "err":
            raise RuntimeError("algebra on the device failed:\n" + val)
        return val

    def __getattr__(self, name):
        def call(*args, **kw):
            t_start = time.perf_counter()
            try:
                self.conn.send((name, args, kw))
                return self._reply()
            finally:
                TIMES["calls"] += time.perf_counter() - t_start
        return call

    def close(self):
        try:
            self.conn.send(None)
            self.proc.join(timeout=30)
        except (OSError, ValueError):
            pass


def start(hooks, device=0, nl=None):
    return Proxy(kind(), nl or qgpu.limbs_for(), device, hooks)
