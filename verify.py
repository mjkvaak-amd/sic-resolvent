"""Independent check of the fiducial vectors in results/ (or of fresh output of
resolvent.py), with its own Weyl-Heisenberg operators D_(a,b) = X^a Z^b and no
code shared with the construction:

  numpy, double precision   the d^2 vectors D_(a,b) psi have pairwise overlaps
                            |<.|.>|^2 = 1/(d+1); all pairs for d <= 60, above
                            that the d^2 - 1 overlaps with psi itself (the others
                            are equal to these, D_p^+ D_q being a phase times D_(q-p))
  gmpy2, the stored digits  |<psi|D_(a,b) psi>|^2 = 1/(d+1) for all (a,b) != (0,0)

    python verify.py [--dir DIR] [d ...]    # default: every DIR/sic_d.json, DIR = results

Exit code 0 if every vector checked satisfies the SIC equations to within 100
units of its last stored digit. Time grows like d^3: seconds up to d = 60, about
a minute at d = 200, some ten minutes at d = 512 (one core).
"""
import glob
import json
import os
import re
import sys
from operator import mul

import gmpy2
import numpy as np


def check_double(rec):
    d = rec["d"]
    psi = np.array([float(re_) + 1j * float(im) for re_, im in rec["fiducial"]])
    psi /= np.linalg.norm(psi)
    if d <= 60:
        w = np.exp(2j * np.pi / d)
        V = np.array([np.roll(w ** (b * np.arange(d)) * psi, a) for a in range(d) for b in range(d)])
        G = np.abs(V.conj() @ V.T) ** 2
        return np.max(np.abs(G[~np.eye(d * d, dtype=bool)] - 1 / (d + 1)))
    # <psi|X^a Z^b psi> = sum_y conj(psi_y) psi_(y-a) w^(b(y-a)): one FFT per a
    ov = np.array([np.fft.fft(np.conj(np.roll(psi, -a)) * psi) for a in range(d)])
    dev = np.abs(np.abs(ov) ** 2 - 1 / (d + 1))
    dev[0, 0] = 0
    return dev.max()


def check_digits(rec):
    """Largest | |<psi|D_(a,b) psi>|^2 - 1/(d+1) | at the precision of the stored digits."""
    d = rec["d"]
    digits = max(len(re.sub(r"[^0-9]", "", x.split("e")[0]).lstrip("0")) for pair in rec["fiducial"] for x in pair)
    with gmpy2.context(gmpy2.get_context(), precision=int(3.33 * digits) + 40):
        psi = [gmpy2.mpc(gmpy2.mpfr(a), gmpy2.mpfr(b)) for a, b in rec["fiducial"]]
        norm = sum(gmpy2.norm(v) for v in psi)
        two_pi = 2 * gmpy2.const_pi()
        w = [gmpy2.mpc(gmpy2.cos(two_pi * j / d), gmpy2.sin(two_pi * j / d)) for j in range(d)]
        rows = [[w[(b * y) % d] for y in range(d)] for b in range(d)]
        target = gmpy2.mpfr(1) / (d + 1)
        worst = gmpy2.mpfr(0)
        for a in range(d):
            u = [psi[(y + a) % d].conjugate() * psi[y] for y in range(d)]
            for b in range(d):
                if a or b:
                    worst = max(worst, abs(gmpy2.norm(sum(map(mul, u, rows[b])) / norm) - target))
        return float(worst), digits


if __name__ == "__main__":
    args = sys.argv[1:]
    here = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(here, "results")
    if "--dir" in args:
        i = args.index("--dir")
        folder = args[i + 1]
        del args[i:i + 2]
    paths = [os.path.join(folder, f"sic_{d}.json") for d in args] or sorted(
        glob.glob(os.path.join(folder, "sic_*.json")), key=lambda p: int(re.findall(r"\d+", p)[-1]))
    ok = bool(paths)
    for path in paths:
        with open(path) as fh:
            rec = json.load(fh)
        hp, digits = check_digits(rec)
        good = hp < 10.0 ** (2 - digits)
        ok &= good
        print(f"d={rec['d']:3d}  {rec['K']:>14}  classes {rec['ray_class_group_order']:7d}"
              f"   max |overlap^2 - 1/(d+1)|: double {check_double(rec):.1e},"
              f" {digits} digits {hp:.1e}   {'ok' if good else 'FAILED'}", flush=True)
    sys.exit(0 if ok else 1)
