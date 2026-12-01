"""Exact recognition of elements of O_K, K = Q(sqrt(D0)), from one real
embedding and a bound on the other embedding."""
from mpmath import mp, mpf, sqrt, nint, log, ceil


class NeedDigits(Exception):
    """The working precision does not single out one element of O_K."""


def recognise(v, bound, D0, scale=1):
    """The unique (a, b) in Z^2 with a + b*w = v (to working accuracy) and
    |a + b*w'| <= bound, where w = sqrt(D0) or (1+sqrt(D0))/2.

    Closest-vector problem in the plane lattice (a, b) -> (S*(a + b*w), a + b*w'),
    S ~ bound/accuracy, target (S*v, 0). A solution lies within sqrt(5)*bound of
    the target; if the shortest lattice vector is longer than twice that, there is
    at most one, and it is the closest vector (found from the Lagrange-Gauss
    reduced basis). `scale` is the size of the terms v was summed from (v itself
    may be 0 by cancellation); v is trusted to scale * 10^(8 - digits). Raises
    NeedDigits if the accuracy does not single out one element, or none fits.
    Digits needed: log10(scale) + log10(bound) + 9."""
    acc = max(mpf(1), abs(v), scale) * mpf(10) ** (-mp.dps + 8)
    with mp.workdps(3 * mp.dps):      # sqrt(D0) is exact; only v is approximate
        return _recognise(mpf(v), mpf(bound), acc, D0)


_RED = {}


def _reduced(e, D0):
    """Lagrange-Gauss reduced basis of the lattice for S = 2^e: image vectors with
    their integer coordinates, the determinant and the shortest length."""
    key = (e, D0, mp.prec)
    if key not in _RED:
        half = D0 % 4 == 1
        r = sqrt(mpf(D0))
        w = (1 + r) / 2 if half else r
        wc = (1 - r) / 2 if half else -r
        S = mpf(2) ** e
        u = [S, mpf(1), 1, 0]
        t = [S * w, wc, 0, 1]
        dot = lambda p, q: p[0] * q[0] + p[1] * q[1]
        while True:
            if dot(u, u) > dot(t, t):
                u, t = t, u
            k = int(nint(dot(u, t) / dot(u, u)))
            if k == 0:
                break
            t = [t[0] - k * u[0], t[1] - k * u[1], t[2] - k * u[2], t[3] - k * u[3]]
        _RED[key] = (u, t, u[0] * t[1] - u[1] * t[0], sqrt(dot(u, u)), w, wc, S)
    return _RED[key]


def _recognise(v, bound, acc, D0):
    e = int(ceil(log(bound / acc, 2)))
    u, t, det, shortest, w, wc, S = _reduced(e, D0)
    if shortest <= 2 * sqrt(mpf(5)) * bound:
        raise NeedDigits(f"accuracy {mp.nstr(acc, 3)} with bound {mp.nstr(bound, 3)} is not decisive")
    tx = S * v
    cu = int(nint(tx * t[1] / det))
    ct = int(nint(-u[1] * tx / det))
    hits = []
    for du in (-1, 0, 1):
        for dt in (-1, 0, 1):
            a = (cu + du) * u[2] + (ct + dt) * t[2]
            b = (cu + du) * u[3] + (ct + dt) * t[3]
            if abs(a + b * w - v) <= acc and abs(a + b * wc) <= bound:
                hits.append((a, b))
    if len(hits) != 1:
        raise NeedDigits(f"{len(hits)} candidates for {mp.nstr(v, 20)}")
    return hits[0]


def conj_val(a, b, D0):
    """Value of the conjugate a + b*w', to full relative precision: a and b can
    be many digits longer than the value."""
    a, b = int(a), int(b)
    with mp.workprec(mp.prec + max(abs(a), abs(b)).bit_length() + 8):
        r = sqrt(mpf(D0))
        v = a + b * ((1 - r) / 2 if D0 % 4 == 1 else -r)
    return +v


def squarefree(n):
    f, k = 1, 2
    while k * k <= n:
        while n % (k * k) == 0:
            n //= k * k
            f *= k
        k += 1
    return n, f
