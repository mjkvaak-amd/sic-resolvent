// Body of mpgpu.h: the number type and its operations for the limb count NL.
// No include guard on purpose (see mpgpu.h).
struct mpf {
    int32_t s;
    int32_t e;
    uint32_t m[NL];
};

struct mpconst {
    mpf ln2, halfpi, twopi;
    mpf invfact[NFACT];     // 1/j!
    int32_t texp;           // terms of the exponential series
    int32_t tsin;           // terms of each of the sine and cosine series
    int32_t ninv;           // Newton steps of the reciprocal
    int32_t pad;
};

DEV mpf mp_zero() {
    mpf r;
    r.s = 0; r.e = 0;
    for (int i = 0; i < NL; i++) r.m[i] = 0;
    return r;
}

DEV double mp_pow2(int e) {       // 2^e as a double, clamped to the normal range
    if (e > 1023) e = 1023;
    if (e < -1022) e = -1022;
    uint64_t u = (uint64_t)(e + 1023) << 52;
    double d;
    __builtin_memcpy(&d, &u, 8);
    return d;
}

DEV mpf mp_set_d(double x) {      // exact; x finite and normal, or zero
    mpf r = mp_zero();
    if (x == 0.0) return r;
    uint64_t u;
    __builtin_memcpy(&u, &x, 8);
    int be = (int)((u >> 52) & 0x7ff);
    uint64_t mant = ((u & ((1ull << 52) - 1)) | (1ull << 52)) << 11;
    r.s = (u >> 63) ? -1 : 1;
    r.e = be - 1022;
    r.m[NL - 1] = (uint32_t)(mant >> 32);
    r.m[NL - 2] = (uint32_t)mant;
    return r;
}

DEV double mp_mant_d(const mpf &a) {   // the mantissa as a double in [0.5, 1)
    uint64_t top = ((uint64_t)a.m[NL - 1] << 32) | a.m[NL - 2];
    return (double)(top >> 11) * (1.0 / 9007199254740992.0);
}

DEV double mp_to_d(const mpf &a) {
    if (a.s == 0) return 0.0;
    double d = mp_mant_d(a);
    int e = a.e;
    if (e > 1000) { d *= mp_pow2(1000); e -= 1000; }
    if (e < -1000) { d *= mp_pow2(-1000); e += 1000; }
    d *= mp_pow2(e);
    return a.s < 0 ? -d : d;
}

DEV mpf mp_neg(mpf a) { a.s = -a.s; return a; }
DEV mpf mp_abs(mpf a) { if (a.s < 0) a.s = 1; return a; }
DEV mpf mp_mul2k(mpf a, int k) { if (a.s) a.e += k; return a; }

DEV int mp_cmp_abs(const mpf &a, const mpf &b) {
    if (a.s == 0 || b.s == 0) return (a.s != 0) - (b.s != 0);
    if (a.e != b.e) return a.e > b.e ? 1 : -1;
    for (int i = NL - 1; i >= 0; i--)
        if (a.m[i] != b.m[i]) return a.m[i] > b.m[i] ? 1 : -1;
    return 0;
}

DEV int mp_cmp(const mpf &a, const mpf &b) {
    if (a.s != b.s) return a.s > b.s ? 1 : -1;
    if (a.s == 0) return 0;
    int c = mp_cmp_abs(a, b);
    return a.s > 0 ? c : -c;
}

// Short product: the columns below NL-2 are dropped, which costs less than
// NL^2 / 2^33 units in the last place.
DEV mpf mp_mul(const mpf &a, const mpf &b) {
    mpf r;
    if (a.s == 0 || b.s == 0) return mp_zero();
    uint32_t t[NL + 1];
    uint64_t lo = 0;
    uint32_t hi = 0;
    for (int c = NL - 2; c <= 2 * NL - 2; c++) {
        int i0 = c - (NL - 1);
        if (i0 < 0) i0 = 0;
        int i1 = c < NL - 1 ? c : NL - 1;
        for (int i = i0; i <= i1; i++) {
            uint64_t p = (uint64_t)a.m[i] * b.m[c - i];
            lo += p;
            hi += (lo < p);
        }
        if (c >= NL - 1) t[c - (NL - 1)] = (uint32_t)lo;
        lo = (lo >> 32) | ((uint64_t)hi << 32);
        hi = 0;
    }
    t[NL] = (uint32_t)lo;
    r.s = a.s * b.s;
    r.e = a.e + b.e;
    if (t[NL] & 0x80000000u) {
        for (int i = 0; i < NL; i++) r.m[i] = t[i + 1];
    } else {
        for (int i = 0; i < NL; i++) r.m[i] = (t[i + 1] << 1) | (t[i] >> 31);
        r.e -= 1;
    }
    return r;
}

DEV mpf mp_sqr(const mpf &a) { return mp_mul(a, a); }

// Sum with one guard limb, so a difference of nearby numbers is exact.
DEV mpf mp_add(const mpf &a, const mpf &b) {
    if (a.s == 0) return b;
    if (b.s == 0) return a;
    const mpf *x = &a, *y = &b;
    if (a.e < b.e) { x = &b; y = &a; }
    int d = x->e - y->e;
    if (d > 32 * NL + 31) return *x;
    uint32_t tx[NL + 1], ty[NL + 1], res[NL + 2];
    int q = d >> 5, r = d & 31;
    tx[0] = 0;
    for (int i = 0; i < NL; i++) tx[i + 1] = x->m[i];
    for (int i = 0; i <= NL; i++) {
        int k = i + q;                       // limb k of (0, y.m)
        uint32_t lo = (k >= 1 && k <= NL) ? y->m[k - 1] : 0;
        uint32_t hi = (k + 1 >= 1 && k + 1 <= NL) ? y->m[k] : 0;
        ty[i] = r ? ((lo >> r) | (hi << (32 - r))) : lo;
    }
    mpf out;
    if (x->s == y->s) {
        uint64_t c = 0;
        for (int i = 0; i <= NL; i++) {
            c += (uint64_t)tx[i] + ty[i];
            res[i] = (uint32_t)c;
            c >>= 32;
        }
        out.s = x->s;
        out.e = x->e;
        if (c) {
            for (int i = 0; i < NL; i++) out.m[i] = (res[i + 1] >> 1) | ((i + 2 <= NL ? res[i + 2] : 1u) << 31);
            out.e += 1;
        } else {
            for (int i = 0; i < NL; i++) out.m[i] = res[i + 1];
        }
        return out;
    }
    int cmp = 0;
    for (int i = NL; i >= 0 && cmp == 0; i--)
        if (tx[i] != ty[i]) cmp = tx[i] > ty[i] ? 1 : -1;
    if (cmp == 0) return mp_zero();
    const uint32_t *big = cmp > 0 ? tx : ty, *small = cmp > 0 ? ty : tx;
    int64_t bw = 0;
    for (int i = 0; i <= NL; i++) {
        bw += (int64_t)big[i] - small[i];
        res[i] = (uint32_t)bw;
        bw >>= 32;
    }
    int top = NL;
    while (res[top] == 0) top--;
    int lz = __builtin_clz(res[top]);
    int sh = (NL - top) * 32 + lz;           // left shift of the NL+1 limbs
    int sq = sh >> 5, sr = sh & 31;
    for (int i = NL; i >= 1; i--) {          // limb i of the shifted number
        int k = i - sq;
        uint32_t hi = k >= 0 ? res[k] : 0;
        uint32_t lo = k - 1 >= 0 ? res[k - 1] : 0;
        out.m[i - 1] = sr ? ((hi << sr) | (lo >> (32 - sr))) : hi;
    }
    out.s = cmp > 0 ? x->s : y->s;
    out.e = x->e - sh;
    return out;
}

DEV mpf mp_sub(const mpf &a, const mpf &b) { return mp_add(a, mp_neg(b)); }

DEV mpf mp_mul_ui(const mpf &a, uint32_t k) {
    if (a.s == 0 || k == 0) return mp_zero();
    uint32_t t[NL + 1];
    uint64_t c = 0;
    for (int i = 0; i < NL; i++) {
        c += (uint64_t)a.m[i] * k;
        t[i] = (uint32_t)c;
        c >>= 32;
    }
    t[NL] = (uint32_t)c;
    mpf r;
    r.s = a.s;
    if (t[NL] == 0) {
        for (int i = 0; i < NL; i++) r.m[i] = t[i];
        r.e = a.e;
        return r;
    }
    int sh = 32 - __builtin_clz(t[NL]);      // 1..32: right shift
    for (int i = 0; i < NL; i++)
        r.m[i] = sh == 32 ? t[i + 1] : ((t[i] >> sh) | (t[i + 1] << (32 - sh)));
    r.e = a.e + sh;
    return r;
}

DEV mpf mp_mul_si(const mpf &a, int32_t k) {
    mpf r = mp_mul_ui(a, k < 0 ? (uint32_t)(-(int64_t)k) : (uint32_t)k);
    if (k < 0) r.s = -r.s;
    return r;
}

DEV mpf mp_one() { return mp_set_d(1.0); }

DEV mpf mp_inv(const mpf &a, const mpconst &C) {
    mpf x = mp_set_d(1.0 / mp_mant_d(a));
    x.e -= a.e;
    x.s = a.s;
    mpf two = mp_set_d(2.0);
    for (int it = 0; it < C.ninv; it++)
        x = mp_mul(x, mp_sub(two, mp_mul(a, x)));
    return x;
}

DEV int64_t mp_round_d(double x) { return (int64_t)(x < 0 ? x - 0.5 : x + 0.5); }

DEV mpf mp_exp(const mpf &x, const mpconst &C) {
    if (x.s == 0) return mp_one();
    int32_t k = (int32_t)mp_round_d(mp_to_d(x) * 1.4426950408889634);
    mpf r = mp_sub(x, mp_mul_si(C.ln2, k));
    r = mp_mul2k(r, -8);
    mpf acc = C.invfact[C.texp];
    for (int j = C.texp - 1; j >= 0; j--) acc = mp_add(mp_mul(acc, r), C.invfact[j]);
    for (int i = 0; i < 8; i++) acc = mp_sqr(acc);
    acc.e += k;
    return acc;
}

DEV void mp_sincos(const mpf &x, const mpconst &C, mpf &sn, mpf &cs) {
    if (x.s == 0) { sn = mp_zero(); cs = mp_one(); return; }
    int64_t k = mp_round_d(mp_to_d(x) * 0.6366197723675814);
    mpf r = mp_sub(x, mp_mul_si(C.halfpi, (int32_t)k));
    r = mp_mul2k(r, -8);
    mpf nv = mp_neg(mp_sqr(r));
    mpf c = C.invfact[2 * C.tsin], s = C.invfact[2 * C.tsin + 1];
    for (int j = C.tsin - 1; j >= 0; j--) {
        c = mp_add(mp_mul(c, nv), C.invfact[2 * j]);
        s = mp_add(mp_mul(s, nv), C.invfact[2 * j + 1]);
    }
    s = mp_mul(s, r);
    mpf one = mp_one();
    for (int i = 0; i < 8; i++) {            // angle doubling
        mpf s2 = mp_mul2k(mp_mul(s, c), 1);
        c = mp_sub(one, mp_mul2k(mp_sqr(s), 1));
        s = s2;
    }
    switch ((int)(((k % 4) + 4) % 4)) {
    case 0: sn = s; cs = c; break;
    case 1: sn = c; cs = mp_neg(s); break;
    case 2: sn = mp_neg(s); cs = mp_neg(c); break;
    default: sn = mp_neg(c); cs = s; break;
    }
}

// Nearest integer, ties away from zero; exact while the integer has at most 32 NL bits.
DEV mpf mp_rint(const mpf &a) {
    if (a.s == 0 || a.e < 0) return mp_zero();          // |a| < 1/2
    mpf half = mp_zero();
    half.s = a.s;
    half.m[NL - 1] = 0x80000000u;                       // s / 2
    mpf y = mp_add(a, half);
    int fb = 32 * NL - y.e;                             // bits after the binary point
    if (fb <= 0) return y;
    int q = fb >> 5, r = fb & 31;
    for (int i = 0; i < q && i < NL; i++) y.m[i] = 0;
    if (r && q < NL) y.m[q] &= ~((1u << r) - 1u);
    return y;
}
