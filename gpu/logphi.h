// log of the Faddeev function: the same sum as _log_phi_at in qdl.py, one call
// per integral. Compiles for the host and for a GPU thread.
//
//   log phi_b(iy) = int_{R+iL} exp(2yw) / (4 w sinh(bw) sinh(w/b)) dw
//
// as a trapezoid sum with step h on the line Im w = L, plus the poles below 2L
// with their weights. The caller picks L (in a gap between poles), h, the number
// of points n and the pole counts k1 (poles i pi k/b) and k2 (poles i pi k b).
#pragma once
#include "mpgpu.h"

struct qitem {
    mpf y, b;
    double L, h;
    int32_t n, k1, k2, pad;
};

struct qres {
    mpf re, im;
    int32_t lost;      // bits lost to the smallest sine; 1 << 20 if a sine vanished
    int32_t pad;
};

DEV void logphi_one(const qitem &in, const mpconst &C, qres &out) {
    const mpf one = mp_one();
    const mpf L = mp_set_d(in.L), h = mp_set_d(in.h);
    const mpf b = in.b, y = in.y;
    const mpf ib = mp_inv(b, C);
    const mpf ih = mp_inv(h, C);
    mpf c1, s1, c2, s2, c3, s3;
    mp_sincos(mp_mul(b, L), C, s1, c1);
    mp_sincos(mp_mul(ib, L), C, s2, c2);
    const mpf r1 = mp_exp(mp_mul(b, h), C), r2 = mp_exp(mp_mul(ib, h), C);
    const mpf r3 = mp_exp(mp_mul2k(mp_mul(y, h), 1), C);
    const mpf q1 = mp_inv(r1, C), q2 = mp_inv(r2, C), q3 = mp_inv(r3, C);
    mpf a1 = one, a2 = one, a3 = one, i1 = one, i2 = one, i3 = one;
    mpf tr = mp_zero(), ti = mp_zero(), s = mp_zero();
    for (int k = 0; k < in.n; k++) {
        a1 = mp_mul(a1, r1); i1 = mp_mul(i1, q1);
        a2 = mp_mul(a2, r2); i2 = mp_mul(i2, q2);
        a3 = mp_mul(a3, r3); i3 = mp_mul(i3, q3);
        s = mp_add(s, h);
        const mpf x1 = mp_mul(c1, mp_sub(a1, i1)), y1 = mp_mul(s1, mp_add(a1, i1));   // 2 sinh(b w)
        const mpf x2 = mp_mul(c2, mp_sub(a2, i2)), y2 = mp_mul(s2, mp_add(a2, i2));   // 2 sinh(w/b)
        const mpf px = mp_sub(mp_mul(x1, x2), mp_mul(y1, y2));
        const mpf py = mp_add(mp_mul(x1, y2), mp_mul(y1, x2));
        const mpf qx = mp_sub(mp_mul(px, s), mp_mul(py, L));
        const mpf qy = mp_add(mp_mul(px, L), mp_mul(py, s));
        const mpf inn = mp_inv(mp_add(mp_sqr(qx), mp_sqr(qy)), C);
        tr = mp_add(tr, mp_mul(mp_mul(qx, mp_sub(a3, i3)), inn));
        ti = mp_sub(ti, mp_mul(mp_mul(qy, mp_add(a3, i3)), inn));
    }
    mp_sincos(mp_mul2k(mp_mul(y, L), 1), C, s3, c3);
    const mpf den = mp_mul2k(mp_mul(mp_mul(s1, s2), L), 2);
    mpf smallest = mp_abs(mp_mul2k(mp_mul(s1, s2), 2));
    int bad = den.s == 0;
    const mpf mid = bad ? mp_zero() : mp_inv(den, C);                // the integrand at s = 0 is i*mid
    mpf re = mp_mul(h, mp_sub(mp_sub(mp_mul(c3, tr), mp_mul(s3, ti)), mp_mul(s3, mid)));
    mpf im = mp_mul(h, mp_add(mp_add(mp_mul(c3, ti), mp_mul(s3, tr)), mp_mul(c3, mid)));
    // poles: 2 pi i Res = -i (-1)^k exp(2 pi i y k/c) / (2 k sin(pi k/c^2)), c = b and 1/b
    const mpf pi = mp_mul2k(C.halfpi, 1);
    const mpf g0 = mp_exp(mp_neg(mp_mul(mp_mul(C.twopi, L), ih)), C);
    for (int which = 0; which < 2; which++) {
        const mpf ic = which == 0 ? ib : b;                          // 1/c
        const int K = which == 0 ? in.k1 : in.k2;
        const mpf step = mp_mul(pi, ic);                             // the k-th pole is at i*k*step
        mpf ec, es, dc, ds;
        mp_sincos(mp_mul(mp_mul(C.twopi, y), ic), C, es, ec);        // exp(2 pi i y/c)
        mp_sincos(mp_mul(pi, mp_sqr(ic)), C, ds, dc);                // exp(i pi/c^2)
        const mpf rho = mp_exp(mp_mul(mp_mul(C.twopi, step), ih), C);
        mpf g = g0;
        mpf pc = one, ps = mp_zero(), tc = one, ts = mp_zero();
        for (int k = 1; k <= K; k++) {
            const mpf npc = mp_sub(mp_mul(pc, ec), mp_mul(ps, es));
            ps = mp_add(mp_mul(pc, es), mp_mul(ps, ec));
            pc = npc;
            const mpf ntc = mp_sub(mp_mul(tc, dc), mp_mul(ts, ds));
            ts = mp_add(mp_mul(tc, ds), mp_mul(ts, dc));
            tc = ntc;
            g = mp_mul(g, rho);
            if (mp_cmp_abs(ts, smallest) < 0) smallest = mp_abs(ts);
            const mpf d = mp_mul_ui(mp_mul(ts, mp_sub(one, g)), 2 * (uint32_t)k);
            if (d.s == 0) { bad = 1; continue; }
            mpf wgt = mp_inv(d, C);
            if (k & 1) wgt = mp_neg(wgt);
            re = mp_add(re, mp_mul(ps, wgt));                        // -i (pc + i ps) = ps - i pc
            im = mp_sub(im, mp_mul(pc, wgt));
        }
    }
    out.re = re;
    out.im = im;
    out.lost = (bad || smallest.s == 0) ? (1 << 20) : (smallest.e < 1 ? 1 - smallest.e : 0);
    out.pad = 0;
}
