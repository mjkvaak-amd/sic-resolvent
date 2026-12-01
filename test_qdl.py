"""Checks of qdl.py against statements proved in arXiv:2609.21892: the closed-form
identity of its introduction, and for dimension M the symmetries of the special
values and the quadratic identity of Theorem 7 (the ghost fiducial; it holds for
one sign of the bicharacter, the other sign is printed for contrast).

    python test_qdl.py [M] [digits]        # default 5, 40; exit code 0 if all hold
"""
import sys
import time

from mpmath import mp, mpf, mpc, exp, pi, sqrt, matrix, eye, mnorm

from qdl import QF, Lattice, _log_phi

mp.dps = int(sys.argv[2]) if len(sys.argv) > 2 else 40


def check_intro():
    """phi_b(z) for b^2 = (5+sqrt21)/2, z = i/sqrt12 (identity in the intro)."""
    b = sqrt((5 + sqrt(21)) / 2)
    t0 = time.time()
    got = exp(_log_phi(1 / sqrt(mpf(12)), b))
    want = (sqrt(3) + 1j) * sqrt(1 + sqrt(21) - sqrt(6 + 2 * sqrt(21))) / 4
    print(f"intro identity: |got - want| = {mp.nstr(abs(got - want), 3)}"
          f"  ({time.time() - t0:.1f} s per evaluation)")
    return abs(got - want)


def ghost(M):
    """Theorem 7: P from F_gamma on (1/M)Z[eps]/Z[eps], gamma = alpha^3."""
    D = (M + 1) * (M - 3)
    eps = QF(M - 1, 1, D) / 2
    one = QF(1, 0, D)
    L = Lattice(eps, one, eps * eps * eps)
    print(f"M={M}: gamma={L.gamma}, cycle length {len(L.cyc)}, mu=e({L.mu_k}/24),"
          f" N={L.N}")
    F = {}
    t0 = time.time()
    for i in range(M):
        for j in range(M):
            F[i, j] = L.E((i * eps + j) / M)
    print(f"  {M * M} values in {time.time() - t0:.0f} s")
    # symmetry F(eps z) = F(z), conjugation, reflection
    worst = 0
    for (i, j), f in F.items():
        k, l = (-j) % M, (i + (M - 1) * j) % M      # eps*(i eps + j)
        worst = max(worst, abs(f - F[k, l]))
        if (i, j) != (0, 0):
            g = L.gauss((i * eps + j) / M)
            worst = max(worst, abs(f.conjugate() - f * g))
            worst = max(worst, abs(f * F[(-i) % M, (-j) % M] - 1 / g))
    print(f"  symmetry, conjugation and reflection: max error {mp.nstr(worst, 3)}")
    e = eps.val()
    resid = {}
    for sgn in (1, -1):
        P = matrix(M, M)
        for i in range(M):
            for j in range(M):
                c = F[i, j] * (-1) ** (i + j) * exp(1j * pi * mpf(i * i + j * j) / M) / M
                # (q^i p^j f)(y) = e_M(sgn*i*y) f(y + j)
                for y in range(M):
                    P[y, (y + j) % M] += c * exp(2j * pi * mpf(sgn * i * y) / M)
        R = (P - sqrt(e) * eye(M)) * (P + eye(M) / sqrt(e))
        resid[sgn] = mnorm(R, 'f')
        print(f"  bicharacter sign {sgn:+d}: |(P - e^1/2)(P + e^-1/2)| ="
              f" {mp.nstr(resid[sgn], 3)}")
    return max(worst, resid[1])


if __name__ == "__main__":
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    err = max(check_intro(), ghost(M))
    ok = err < M * M * mpf(10) ** (8 - mp.dps)
    print("ok" if ok else "FAILED")
    sys.exit(0 if ok else 1)
