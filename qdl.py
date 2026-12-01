"""Special values of the modular quantum dilogarithm at real quadratic points.

Implements E_{I,eps}(x) of Radchenko-Wheeler (manuscript of 4 Oct 2026,
Definition 1) from the definitions in arXiv:2609.21892, section 2:

  Phi_S(w; t)          Faddeev's quantum dilogarithm, eq. (9): trapezoid sum on a
                       raised line plus weighted residues
  Phi_{gamma,m,n}      product formula (20) along the minus continued fraction
  mu_gamma             eta multiplier, exact (Dedekind sums)

Field elements are exact (Fractions); only the final evaluation is numeric.
"""
from fractions import Fraction as Fr
import math
from math import gcd

import gmpy2
from mpmath import mp, mpf, mpc, exp, expm1, pi, sqrt, log, floor, ceil, nint


# ---------------------------------------------------------------- field
class QF:
    """a + b*sqrt(D), a and b rational, D a fixed non-square positive integer."""
    __slots__ = ("a", "b", "D")

    def __init__(self, a, b, D):
        self.a, self.b, self.D = Fr(a), Fr(b), D

    def _c(self, o):
        return o if isinstance(o, QF) else QF(o, 0, self.D)

    def __add__(self, o):
        o = self._c(o)
        return QF(self.a + o.a, self.b + o.b, self.D)
    __radd__ = __add__

    def __neg__(self):
        return QF(-self.a, -self.b, self.D)

    def __sub__(self, o):
        return self + (-self._c(o))

    def __rsub__(self, o):
        return self._c(o) - self

    def __mul__(self, o):
        o = self._c(o)
        return QF(self.a * o.a + self.b * o.b * self.D,
                  self.a * o.b + self.b * o.a, self.D)
    __rmul__ = __mul__

    def conj(self):
        return QF(self.a, -self.b, self.D)

    def norm(self):
        return self.a * self.a - self.b * self.b * self.D

    def inv(self):
        n = self.norm()
        return QF(self.a / n, -self.b / n, self.D)

    def __truediv__(self, o):
        return self * self._c(o).inv()

    def __rtruediv__(self, o):
        return self._c(o) * self.inv()

    def __eq__(self, o):
        o = self._c(o)
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def sign(self):
        """Sign of the real number a + b*sqrt(D), exactly."""
        a, b = self.a, self.b
        if b == 0:
            return (a > 0) - (a < 0)
        if a == 0:
            return (b > 0) - (b < 0)
        sa, sb = (a > 0) - (a < 0), (b > 0) - (b < 0)
        if sa == sb:
            return sa
        return sa if a * a > b * b * self.D else sb

    def tpos(self):
        return self.sign() > 0 and self.conj().sign() > 0

    def val(self):
        return mpf(self.a.numerator) / self.a.denominator + \
            mpf(self.b.numerator) / self.b.denominator * sqrt(self.D)

    def floor(self):
        f = int(floor(self.val()))
        while (self - f).sign() < 0:
            f -= 1
        while (self - (f + 1)).sign() >= 0:
            f += 1
        return f

    def __repr__(self):
        return f"({self.a}+{self.b}r{self.D})"


def coords(x, b1, b2):
    """Rational (u, v) with x = u*b1 + v*b2."""
    det = b1.a * b2.b - b1.b * b2.a
    u = (x.a * b2.b - x.b * b2.a) / det
    v = (b1.a * x.b - b1.b * x.a) / det
    return u, v


# ---------------------------------------------------------------- Faddeev
def _to_mpfr(x):
    sign, man, ex, _ = mpf(x)._mpf_
    v = gmpy2.mpfr(man)
    v = gmpy2.mul_2exp(v, ex) if ex >= 0 else gmpy2.div_2exp(v, -ex)
    return -v if sign else v


def _from_mpfr(v):
    if v == 0:
        return mpf(0)
    man, ex = v.as_mantissa_exp()
    return mpf((int(man), int(ex)))


def _log_phi(y, b):
    """log of phi_b(i*y), |y| < (b + 1/b)/2, b^2 irrational: the integral over
    R + i0 of

        f(w) = exp(2 y w) / (4 sinh(b w) sinh(w/b) w)

    as  T_h + sum_p 2 pi i Res_p f / (1 - exp(2 pi (Im p - L)/h)),  where T_h is
    the trapezoid sum on the line Im w = L and p runs over the poles i pi k/b,
    i pi k b (k >= 1) below height 2L. The weight is what the trapezoid rule
    assigns to a pole: 1 well below the line, 0 well above. The error is
    exp(-2 pi L/h); the work is about (digits) points plus (digits) poles,
    instead of (digits)^2 points on a line under the first pole.

    The points s + iL and -s + iL share one evaluation: with R = 1/(4 sinh sinh w)
    at +s and g = exp(2 y s) the pair contributes exp(2i y L) (g R - conj(R)/g).
    Real MPFR arithmetic; all exponentials are geometric progressions. Poles of
    the two families that nearly coincide cancel; the guard bits follow the
    smallest sine met."""
    guard = 48
    while True:
        val, lost = _log_phi_at(y, b, mp.prec + guard)
        if lost + 24 <= guard:
            return val
        guard = lost + 40


def _log_phi_at(y, b, prec):
    with gmpy2.context(gmpy2.get_context(), precision=prec):
        y, b = _to_mpfr(y), _to_mpfr(b)
        PI = gmpy2.const_pi()
        need = mp.dps * 2.302585092994046 + 22
        bb = b + 1 / b
        rate = bb - 2 * abs(y)
        fb = float(b)
        L0 = need / (2 * math.sqrt(float(rate) * float(bb)))
        # the line goes through the middle of the widest gap between poles near L0
        hs = sorted([math.pi * k / fb for k in range(1, int(3 * L0 * fb / math.pi) + 2)] +
                    [math.pi * k * fb for k in range(1, int(3 * L0 / fb / math.pi) + 2)])
        gaps = [(hs[i + 1] - hs[i], (hs[i + 1] + hs[i]) / 2) for i in range(len(hs) - 1)
                if 0.8 * L0 <= (hs[i + 1] + hs[i]) / 2 <= 1.25 * L0]
        L = gmpy2.mpfr(max(gaps)[1]) if gaps else gmpy2.mpfr(hs[0] / 2)
        h = 2 * PI * L / need
        n = int(need / rate / h) + 2
        c1, s1 = gmpy2.cos(b * L), gmpy2.sin(b * L)
        c2, s2 = gmpy2.cos(L / b), gmpy2.sin(L / b)
        r1, r2, r3 = gmpy2.exp(b * h), gmpy2.exp(h / b), gmpy2.exp(2 * y * h)
        q1, q2, q3 = 1 / r1, 1 / r2, 1 / r3
        one = gmpy2.mpfr(1)
        a1 = a2 = a3 = i1 = i2 = i3 = one
        tr = ti = s = gmpy2.mpfr(0)
        for _ in range(n):
            a1 *= r1; i1 *= q1; a2 *= r2; i2 *= q2; a3 *= r3; i3 *= q3
            s += h
            x1 = c1 * (a1 - i1); y1 = s1 * (a1 + i1)          # 2 sinh(b w)
            x2 = c2 * (a2 - i2); y2 = s2 * (a2 + i2)          # 2 sinh(w/b)
            px = x1 * x2 - y1 * y2; py = x1 * y2 + y1 * x2
            qx = px * s - py * L; qy = px * L + py * s
            nn = qx * qx + qy * qy
            tr += qx * (a3 - i3) / nn
            ti -= qy * (a3 + i3) / nn
        c3, s3 = gmpy2.cos(2 * y * L), gmpy2.sin(2 * y * L)
        mid = 1 / (4 * s1 * s2 * L)                            # R at s = 0 is i*mid
        re = h * (c3 * tr - s3 * ti - s3 * mid)
        im = h * (c3 * ti + s3 * tr + c3 * mid)
        # poles: 2 pi i Res = -i (-1)^k exp(2 pi i y k/c) / (2 k sin(pi k/c^2)), c = b and 1/b
        smallest = abs(4 * s1 * s2)
        for c in (b, 1 / b):
            step = PI / c                                       # the k-th pole is at i*k*step
            ph = 2 * PI * y / c
            ec, es = gmpy2.cos(ph), gmpy2.sin(ph)               # exp(2 pi i y/c)
            ang = PI / (c * c)
            dc, ds = gmpy2.cos(ang), gmpy2.sin(ang)             # exp(i pi/c^2)
            rho = gmpy2.exp(2 * PI * step / h)
            g = gmpy2.exp(-2 * PI * L / h)
            pc, ps, tc, ts = one, gmpy2.mpfr(0), one, gmpy2.mpfr(0)
            k = 0
            while (k + 1) * step < 2 * L:
                k += 1
                pc, ps = pc * ec - ps * es, pc * es + ps * ec
                tc, ts = tc * dc - ts * ds, tc * ds + ts * dc
                g *= rho
                smallest = min(smallest, abs(ts))
                wgt = (-1 if k % 2 else 1) / (2 * k * ts * (1 - g))
                re += ps * wgt                                  # -i (pc + i ps) = ps - i pc
                im -= pc * wgt
        lost = max(0, -int(gmpy2.floor(gmpy2.log2(smallest)))) if smallest > 0 else prec
        return mpc(_from_mpfr(re), _from_mpfr(im)), lost


def _log_phi_mp(y, b):
    """Reference implementation of _log_phi in mpmath (slow; used by tests)."""
    big = max(b, 1 / b)
    delta = pi / (2 * big)
    need = mp.dps * log(10) + 12
    h = 2 * pi * delta / need
    rate = b + 1 / b - 2 * abs(y)
    n = int(need / rate / h) + 2
    # geometric progressions: exp(c*(k*h + i*delta)) = exp(i*c*delta)*exp(c*h)^k
    def side(sgn):
        tot = mpc(0)
        s1, s2, s3 = exp(sgn * b * h), exp(sgn * h / b), exp(sgn * 2 * y * h)
        e1 = exp(mpc(0, b * delta)) * (s1 if True else 1)
        e2 = exp(mpc(0, delta / b)) * s2
        e3 = exp(mpc(0, 2 * y * delta)) * s3
        for k in range(1, n + 1):
            w = mpc(sgn * k * h, delta)
            tot += e3 / ((e1 - 1 / e1) * (e2 - 1 / e2) * w)
            e1 *= s1
            e2 *= s2
            e3 *= s3
        return tot
    w0 = mpc(0, delta)
    e1, e2, e3 = exp(b * w0), exp(w0 / b), exp(2 * y * w0)
    mid = e3 / ((e1 - 1 / e1) * (e2 - 1 / e2) * w0)
    return h * (mid + side(1) + side(-1))


def phi_S(w, t):
    """Phi_{S,0,0}(w; t) for real t > 0 and real w off the lattice Z + tZ."""
    w, t = mpf(w), mpf(t)
    fac = mpc(1)
    centre = (t - 1) / 2
    # Phi(w) = (1 - e(w)) Phi(w + t)
    while w - centre > t / 2:
        w -= t
        fac /= -expm1(mpc(0, 2 * pi * w))
    while w - centre < -t / 2:
        fac *= -expm1(mpc(0, 2 * pi * w))
        w += t
    # Phi(w) = Phi(w - 1) / (1 - e(w/t))
    while w - centre > mpf(1) / 2 and w - 1 > -1:
        fac /= -expm1(mpc(0, 2 * pi * w / t))
        w -= 1
    while w - centre < -mpf(1) / 2 and w + 1 < t:
        w += 1
        fac *= -expm1(mpc(0, 2 * pi * w / t))
    b = sqrt(t)
    y = (w - centre) / b
    return fac * exp(_log_phi(y, b))


# ---------------------------------------------------------------- eta
def dedekind(h, k):
    """Dedekind sum s(h, k), k > 0, gcd(h, k) = 1, by the reciprocity law."""
    h %= k
    s, sign = Fr(0), 1
    while h:
        s += sign * (Fr(h, k) + Fr(k, h) + Fr(1, h * k) - 3) / 12
        sign = -sign
        h, k = k % h, h
    return s


def mu_exact(g):
    """k/24 mod 1 with eta(g z) = e(k/24) sqrt(c z + d) eta(z), principal root."""
    a, b, c, d = g
    if c == 0:
        return (Fr(b * d, 24) - (0 if d == 1 else Fr(1, 4))) % 1
    if c < 0:
        return (mu_exact((-a, -b, -c, -d)) + Fr(1, 4)) % 1
    return (Fr(a + d, 24 * c) - dedekind(d, c) / 2 - Fr(1, 8)) % 1


def mu(g):
    fr = mu_exact(g)
    assert fr.denominator in (1, 2, 3, 4, 6, 8, 12, 24)
    return exp(2j * pi * mpf(fr.numerator) / fr.denominator), int(fr * 24)


def eta(z):
    q = exp(2j * pi * z)
    prod, qn = mpc(1), q
    while abs(qn) > mpf(10) ** (-mp.dps - 5):
        prod *= 1 - qn
        qn *= q
    return exp(2j * pi * z / 24) * prod


def mu_numeric(g):
    """Reference: the multiplier from the eta product itself (slow for large c)."""
    a, b, c, d = g
    z = mpc(0, 1) + mpf(1) / 7
    val = eta((a * z + b) / (c * z + d)) / (eta(z) * sqrt(c * z + d))
    k = nint(24 * mp.arg(val) / (2 * pi))
    assert abs(val - exp(2j * pi * k / 24)) < mpf(10) ** (-mp.dps + 8), val
    return exp(2j * pi * k / 24), int(k) % 24


# ---------------------------------------------------------------- lattice
def mat_mul(A, B):
    return (A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
            A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3])


def gauss_reduce(b1, b2):
    """Lagrange-Gauss reduction of the lattice in its Minkowski embedding
    (floating point only steers the exact integer operations)."""
    def emb(v):
        return (v.val(), v.conj().val())
    for _ in range(100000):
        e1_, e2_ = emb(b1), emb(b2)
        n1 = e1_[0] ** 2 + e1_[1] ** 2
        n2 = e2_[0] ** 2 + e2_[1] ** 2
        if n1 > n2:
            b1, b2, e1_, e2_, n1, n2 = b2, b1, e2_, e1_, n2, n1
        dot = e1_[0] * e2_[0] + e1_[1] * e2_[1]
        k = int(nint(dot / n1))
        if k == 0 or 2 * abs(dot) <= n1 * (1 + mpf(10) ** -9):
            return b1, b2
        b2 = b2 - k * b1
    raise RuntimeError("Gauss reduction did not terminate")


def orient(b1, b2):
    """Oriented basis of Z b1 + Z b2 with totally positive second vector."""
    b1, b2 = gauss_reduce(b1, b2)
    if (b1 * b2.conj() - b1.conj() * b2).sign() < 0:
        b1 = -b1
    if b2.tpos():
        return b1, b2
    # find a primitive totally positive vector m*b1 + n*b2 and complete it
    for r in range(1, 400):
        for m in range(-r, r + 1):
            for n in (-r, r) if abs(m) < r else range(-r, r + 1):
                if gcd(m, n) != 1:
                    continue
                v = m * b1 + n * b2
                if v.tpos():
                    # (p, q) with p*n - q*m = 1: new basis (p b1 + q b2, v)
                    g, p, q = _egcd(n, -m)
                    assert g in (1, -1)
                    p, q = p * g, q * g
                    w = p * b1 + q * b2
                    assert (w * v.conj() - w.conj() * v).sign() > 0
                    return w, v
    raise RuntimeError("no totally positive vector found")


def _egcd(a, b):
    if b == 0:
        return (abs(a), (a > 0) - (a < 0), 0)
    g, x, y = _egcd(b, a % b)
    return g, y, x - (a // b) * y


def reduce_basis(b1, b2):
    """Oriented basis with tau = b1/b2 reduced: tau > 1 > tau' > 0."""
    b1, b2 = orient(b1, b2)
    for _ in range(10000):
        tau = b1 / b2
        tc = tau.conj()
        if (tau - 1).sign() > 0 and tc.sign() > 0 and (1 - tc).sign() > 0:
            return b1, b2
        bb = tau.floor() + 1
        b1, b2 = b2, bb * b2 - b1
    raise RuntimeError("reduction did not terminate")


def cycle(tau, eps):
    """Minus continued fraction of reduced tau, repeated until the product of
    the tails equals eps. Returns [(b_j, tau_j)] for j = 1..r (RW eq. (20))."""
    out, t, prod = [], tau, QF(1, 0, tau.D)
    for _ in range(100000):
        bb = t.floor() + 1
        t = 1 / (bb - t)
        out.append((bb, t))
        prod = prod * t
        if t == tau and prod == eps:
            return out
        if (prod - eps).sign() > 0 and t == tau:
            break
    raise RuntimeError("eps is not a power of the fundamental unit of the lattice")


class Lattice:
    """Pseudolattice I = Z b1 + Z b2 with a unit eps > 1 of norm one, eps I = I."""

    def __init__(self, b1, b2, eps):
        self.b1, self.b2 = reduce_basis(b1, b2)
        self.eps = eps
        self.tau = self.b1 / self.b2
        self.cyc = cycle(self.tau, eps)
        g = (1, 0, 0, 1)
        for bb, _ in self.cyc:
            g = mat_mul(g, (bb, -1, 1, 0))
        self.gamma = g
        a, b_, c, d = g
        assert eps * self.b2 == c * self.b1 + d * self.b2, "gamma is not eps"
        assert eps * self.b1 == a * self.b1 + b_ * self.b2
        self.mu, self.mu_k = mu(g)
        self.taus = [t.val() for _, t in self.cyc]
        self.N = int(eps.a * 2) - 2

    def E(self, x):
        """E_{I,eps}(x) for x in (eps-1)^{-1} I."""
        cu, cv = coords(x, self.b1, self.b2)
        if cu.denominator == 1 and cv.denominator == 1:
            return sqrt(self.eps.val())
        # E depends on x modulo the lattice only: take the reduced representative
        x = (cu % 1) * self.b1 + (cv % 1) * self.b2
        u, v = coords((1 / self.eps - 1) * x, self.b1, self.b2)
        assert u.denominator == 1 and v.denominator == 1, "x not in G_{I,eps}"
        u = int(u)
        r = len(self.cyc)
        z = [None] * (r + 1)
        z[r] = (x / self.b2).val()
        for j in range(r, 0, -1):
            z[j - 1] = z[j] / self.taus[j - 1]
        # Phi_{gamma,u,0} = Phi_{gamma,0,-u} at these points (RW26 eq. (16)); with
        # m_r = 0, m_0 = -u every factor of (20) can be centred in its strip.
        m = [0] * (r + 1)
        m[0] = -u
        for j in range(1, r):
            t = self.taus[j - 1]
            m[j] = int(nint(((t - 1) / 2 - z[j] + m[j - 1]) / t))
        val = mpc(1)
        for j in range(1, r + 1):
            t = self.taus[j - 1]
            val *= phi_S(z[j] + m[j] * t - m[j - 1], t)
        return val * self.mu

    def gauss(self, x):
        """<x>_{I,eps} = s_I((eps-1)x) e(omega_I(x, eps x)/2)."""
        u, v = coords((self.eps - 1) * x, self.b1, self.b2)
        s = 1 if (u.numerator % 2 == 0 and v.numerator % 2 == 0) else -1
        x1, x2 = coords(x, self.b1, self.b2)
        y1, y2 = coords(self.eps * x, self.b1, self.b2)
        w = (x1 * y2 - x2 * y1) / 2
        return s * exp(2j * pi * (mpf(w.numerator) / w.denominator))
