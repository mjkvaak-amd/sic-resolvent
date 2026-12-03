# Method

How `resolvent.py` gets from a dimension `d >= 4` to a Weyl-Heisenberg SIC
fiducial, what each step relies on, what it costs, and where it stops.

## Idea

Appleby, Flammia and Kopp build a "ghost" fiducial from special values of Faddeev's
quantum dilogarithm at points of the real quadratic field `K = Q(sqrt((d+1)(d-3)))`.
A SIC is the image of the ghost under a field automorphism that swaps `sqrt(D)`
with `-sqrt(D)`. The special values can be computed (each is a real number times
a root of unity); their images under that automorphism cannot be computed
analytically.

Existing methods apply the automorphism by first writing the ghost numbers exactly,
as minimal polynomials over `K` or as elements of a ring class field found by an
integer-relation algorithm. Those objects have coefficients with about as many
digits as the degree of the field (about 10^5 digits at `d = 100`, by the authors'
account).

Here nothing of high degree is written down. The reciprocity law of Radchenko and
Wheeler says that the Galois conjugates of a special value over `K` are again
special values, of other lattices. So all conjugates over `K` can be computed, and
with them Lagrange resolvents over the Galois group. Products of two or three
resolvents with trivial total character are Galois invariant, so their coordinates
are integers of `K`, and they are small. Each is rounded exactly from a
low-precision value, conjugated, and the conjugated values are recovered from the
conjugated products.

## Procedure

Notation. `D = (d+1)(d-3)`, `eps = (d-1+sqrt(D))/2`, `K = Q(sqrt(D))`, `O = Z[eps]`.
`C` is the ray class group of `O` modulo `d` and both real places: invertible
integral ideals `a` prime to `d` and to the conductor of `O`, modulo principal
ideals `(g)` with `g = 1 mod d`, `g` totally positive. `n = |C|`. Labels are
`p = (i,j)` in `(Z/d)^2` with `x_p = (i*eps + j)/d`.

1. **Values at the first real place.** For each class `b` (ideal `a`) and label `p` put

       f_b(p) = E_{a^{-1}O, eps^3}(x_p) / eps^(3/2)

   where `E` is the Radchenko-Wheeler finite quantum dilogarithm: a 24th root of
   unity times a product of values of Faddeev's function, one per step of the
   minus continued fraction of the lattice `a^{-1}O` (arXiv:2609.21892, eq. (20)).
   `f_b(p)` depends only on the pair (lattice, point) up to totally positive
   scaling, so there are about `h (d^2-1)/3` distinct numbers, `h` the narrow class
   number of `O`. For the trivial class these are the ghost overlaps. A quarter of
   them are computed: `E(-x) = 1/conj(E(x))`, and complex conjugation (next
   paragraph). The root of unity is exact (Dedekind sum).
   Each Faddeev value is one integral (see "The integral").

   The values are not real: `f_b(p0)` is a real number times a `2d`-th root of
   unity. The class of `(g)`, `g = 1 mod d`, `g < 0` at this place and `g > 0` at
   the other, acts as complex conjugation, so it fixes the real factors: they lie
   in the ray class field that is ramified at the other real place only, as in
   Stark's setting, and the second place enters through the roots of unity.
   That class is the Frobenius of this real place, so `f_(cb)(p) = conj(f_b(p))`
   for every class `b` and label `p`, given the reciprocity law. The code computes
   one class of each pair `{b, cb}` and conjugates. Checked against values
   computed separately, on every label orbit, at 14 dimensions from 4 to 28.
   The two classes of a pair have different lattices, and a value costs one
   integral per step of the continued fraction of its lattice, so the code
   computes the class with the shorter cycle.

2. **Resolvents.** For each character `chi` of `C`:
   `F_p(chi) = sum_b conj(chi(b)) f_b(p)`. Take a base label `p0 = (0,1)`.

3. **Invariants.** For characters with product one, the products

       A(chi)      = F_p0(chi) F_p0(chi^-1)
       B(chi,psi)  = F_p0(chi) F_p0(psi) F_p0((chi psi)^-1)
       A_p(chi)    = F_p0(chi) F_p(chi^-1)        (other label orbits, and zeta_d)

   are fixed by `C`. With `m` the order of the characters involved, each such `z`
   and its companions `z^(k)` (every character replaced by its `k`-th power,
   `k` in `(Z/m)^*`) satisfy `z^(k) = sum_{j < phi(m)} c_j e(jk/m)` with `c_j` in
   `O_K`. This linear system is solved for the real numbers `c_j`, one prime power
   of `m` at a time: `Z[zeta_m]` is the tensor product of the `Z[zeta_q]` over the
   prime powers `q` of `m`.

4. **Rounding and conjugation.** `c_j` is the unique `a + b*w` in `O_K` that
   matches the computed value and has `|a + b*w'| <= bound`. The bound is
   elementary because the conjugates of `f_b(p)` at the other real place all have
   modulus `eps^(3/2)`. Replace `c_j` by `c_j' = a + b*w'` and re-sum: this gives
   `A'`, `B'`, `A_p'`, the same invariants at the other real place of `K`.

5. **Solve and transform back.** `G(1)` is the conjugate of the trace
   `sum_b f_b(p0)`, which is itself in `O_K`. With

       G(chi psi) = A'(chi psi) G(chi) G(psi) / B'(chi, psi),

   all `G(chi)` follow from the values on generators. For a generator `eta` of
   relative order `k`, `G(eta)^k` is determined and any `k`-th root may be taken
   (the choice is the choice of Galois conjugate, i.e. of SIC in the orbit).
   `G_p(chi^-1) = A_p'(chi)/G(chi)` gives the other label orbits and the image
   `zeta_d^kappa` of `zeta_d`. Then `g_b(p) = (1/n) sum_chi chi(b) G_p(chi)`.

6. **Fiducial.** With `(q f)(y) = e(y/d) f(y)`, `(s f)(y) = f(y+1)`,
   `rho_p = (-1)^(i+j) e((i^2+j^2)/2d)`, and `b(p)` the class carrying label `p`:

       Pi = (1/d) [ 1 - (d+1)^(-1/2) sum_{p != 0} rho_p^kappa  g_{b(p)} / eps^(3/2)  q^(kappa i) s^j ]

   `Pi` is a rank-one projector with `|tr(Pi D_p)|^2 = 1/(d+1)` for all `p != 0`.
   The script checks this at working precision and writes one column of `Pi`.

## What each step rests on

| Step | Statement used | Source | Status |
| --- | --- | --- | --- |
| the ghost fiducial is a rank-one idempotent | twisted convolution identity | Radchenko-Wheeler arXiv:2609.21892, Thm 7; Appleby-Flammia-Kopp arXiv:2609.39192 | proved (preprints) |
| the `f_b(p)` are the conjugates of `f_1(p)` over `K`, with `C` acting through the lattice | reciprocity law | Radchenko-Wheeler manuscript of 4 Oct 2026, Cor. 1 | claimed, not refereed |
| conjugates at the other real place have modulus `eps^(3/2)` (the bound in step 4, and Hermiticity of `Pi`) | unit-modulus property | same, Prop. 7 | claimed, not refereed |
| invariants lie in `O_K (x) Z[zeta_m]`; rounding is unique | Galois theory, plane lattice reduction | elementary | checked in code |
| step 5 recovers the conjugates | enough resolvents are non-zero | none | observed in every run |

So the guarantee that this works in every dimension is only as good as the
manuscript, which by its own disclaimer consists of arguments generated by language
models and checked by its authors. The outputs do not depend on it: every fiducial
is checked against the definition of a SIC, by the script and again by `verify.py`.

Numerical evidence for the two claimed statements, independent of their proof: in
every run all invariants rounded to a unique element of `O_K`, and all conjugated
values came out with modulus `eps^(3/2)` to the digits printed.

## Precision

Rounding a number needs the digits of the bound at the other place, plus the
digits of the terms summed at this place, plus 9 guard digits. At the other place
every `f_b(p)` has modulus 1 in units of `eps^(3/2)`. At this place they do not:

| d | smallest `abs(f_b(p0))` | largest | digits needed |
| --- | --- | --- | --- |
| 13 | 7e-4 | 0.8 | 24 |
| 23 | 1e-5 | 9 | 32 |
| 41 | 1e-8 | 1e3 | 43 |
| 59 | 2e-11 | 2e5 | 52 |
| 197 | 1.5e-31 | 8.7e23 | 116 |
| 198 | 1.1e-31 | 1.2e24 | 114 |
| 200 | 5.7e-32 | 2.3e24 | 115 |
| 419 | 3.5e-63 | 3.9e54 | 213 |
| 420 | 2.5e-63 | 5.4e54 | 210 |
| 421 | 1.8e-63 | 7.5e54 | 214 |
| 512 | 2.3e-76 | 3.3e67 | 251 |

From `d = 46` on, `log10` of the largest value is within 10% of `0.023 d ln d`.
Over the 20 primes of the scaling runs (71 to 419) the digits needed fit
`2.3 d^0.75` to within 5%, and `d^0.8` describes 197 to 512. This growth rate is
measured, not proved. The digits needed are known
once the values exist, before any rounding; `run.sh` gets them from a cheap first
pass at 40 digits.

## Verification

- `resolvent.py` computes the largest of `|Pi^2 - Pi|`, `|Pi - Pi^+|` and
  `max_p | |tr Pi D_p|^2 - 1/(d+1) |` at working precision ("defect").
- `verify.py` shares no code with it. It reads the stored vector and checks
  `|<psi|D_p psi>|^2 = 1/(d+1)` for all `d^2 - 1` displacement operators at the
  precision of the stored digits (gmpy2), and in double precision (numpy; all
  pairs of the `d^2` vectors for `d <= 60`).
- The order of the ray class group found from prime ideals is checked against
  `h+ |(O/d)^*| / (order of the fundamental totally positive unit mod d)`, with
  `h+` counted separately as the number of cycles of reduced quadratic irrationals.
- `test_qdl.py`: the special-value code reproduces the closed-form identity in the
  introduction of arXiv:2609.21892 and the quadratic identity of its Theorem 7.
- `gpu/test_qg.py`: every operation of the GPU arithmetic against mpmath, and
  16,947 integrals of `d = 197` against the CPU path (largest relative difference
  7e-127 at 125 digits). The `d = 197` fiducial from the GPU path agrees with the
  CPU one in all 117 stored digits.
- With the algebra after the values on the device (see "Algebra on the device"),
  every `d` from 4 to 60 and `d = 197`, `420`, `421`, `512` give the stored
  vectors again: largest difference 4e-126, 2e-222, 3e-226 and 1e-263 for the
  four large ones, and the same counts of rounded numbers and of vanishing
  resolvents. `verify.py` on those four gives the figures of the table in the
  README.

## Cost

### The integral

`log Phi` is the integral over `R + i0` of
`f(w) = exp(2yw) / (4 w sinh(bw) sinh(w/b))`. For a line `Im w = L` and step `h`,

    integral = h * sum_k f(kh + iL) + sum_p 2 pi i Res_p(f) / (1 - exp(2 pi (Im p - L)/h))

over the poles `p = i pi k/b, i pi k b` (`k >= 1`), up to an error `exp(-2 pi L/h)`.
The weight is 1 for poles well below the line and 0 well above, so the sum is
finite. All exponentials are geometric progressions; a term costs about 20
multiplications and the number of terms is linear in the number of digits (about
125 points and 121 poles at 125 digits). It needs `b^2` irrational, which holds
here.

### Stages

Seconds, on the server described in the README.

| Stage | runs on | d = 197 | d = 419 | d = 420 | d = 421 | d = 512 |
| --- | --- | --- | --- | --- | --- | --- |
| ray classes `n` | | 413,952 | 3,745,280 | 995,328 | 3,763,200 | 2,359,296 |
| label orbits | | 1 | 1 | 71 | 3 | 9 |
| working digits | | 125 | 225 | 222 | 226 | 263 |
| first pass at 40 digits (group, keys, values, estimate) | processes + GPUs | not run | 1132 | 4909 | about 1900 | about 1680 |
| group and keys (197: computed; others: read back) | processes | 61 | 111 | about 800 | 177 | 201 |
| special values | processes, or processes + GPUs | 159 CPU; 13 to 20 with 4 GPUs | 296 | about 390 | 680 | 864 |
| base orbit: transforms, rounding, solving | one core | 275 | 2732 | 389 | 1830 | 1326 |
| other label orbits | one process each | none | none | 199 | 662 | 322 |
| projector and checks | processes | 86 (one core at the time) | 154 | 114 | 90 | 115 |

The first pass of `d = 420` spent an hour on the keys of its 71 label orbits, two
thirds of it starting processes; that stage has since been changed to keep one
pool of processes and has not been timed again at that size.

Memory: 6 GB at `d = 197`. At `d = 420` the main process held 39 GB and the 71
label orbits, one process each, exceeded 400 GB together; `--heavy N` limits how
many run at once. With `--gpus` the label orbits go through the device one after
the other and this does not arise.

The last three rows are the runs of 24 November 2026, before those stages were
moved to the device. With `--gpus` they now take, from cached special values:

| Seconds | d = 197 | d = 420 | d = 421 | d = 512 |
| --- | --- | --- | --- | --- |
| base orbit | 4 | 7 | 20 | 41 |
| other label orbits, last transform | 1 | 84 | 62 | 54 |
| projector and checks | 1 | 7 | 7 | 11 |
| of the sum, kernels on the device | 1.0 | 14.3 | 8.7 | 35.6 |
| processes beside the one GPU | 16 | 48 | 48 | 16 |

Of the complete runs only 419 was repeated (next section). A complete `d = 197` run on 16
processes and one GPU took 143 s: group 58, keys 15, special values 66 (of which
the kernels ran 12 GPU-seconds), everything after 4.

### Scaling with the dimension

Twenty complete runs with nothing cached (26 November 2026): both passes of
`run.sh` on 16 processes and one GPU, four side by side on the shared server.
The dimensions are primes `d = 2 mod 3` (inert in `K`, one label orbit): 18 new
ones from 71 to 401, and 197 and 419 again. Seconds; CPU-hours are user plus
system time of both passes; the wall time leaves out compiling the kernels.

| d | classes n | h+ | digits needed / used | integrals | first pass: group, keys, values | run: read back, values, algebra | kernels, GPU-s | wall | CPU-hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 71 | 26,880 | 16 | 58 / 70 | 438,480 | 4, 0, 4 | 1, 3, 6 | 0 | 20 | 0.05 |
| 83 | 36,736 | 16 | 63 / 75 | 709,464 | 5, 1, 5 | 1, 4, 8 | 0 | 27 | 0.07 |
| 101 | 81,600 | 24 | 72 / 84 | 1,703,400 | 12, 2, 11 | 2, 10, 2 | 1 | 43 | 0.14 |
| 113 | 68,096 | 16 | 77 / 89 | 1,927,968 | 9, 2, 10 | 2, 10, 2 | 1 | 38 | 0.12 |
| 131 | 183,040 | 32 | 86 / 98 | 3,723,720 | 23, 6, 18 | 5, 20, 18 | 3 | 104 | 0.28 |
| 149 | 236,800 | 32 | 94 / 106 | 5,527,800 | 34, 7, 24 | 6, 28, 3 | 5 | 117 | 0.38 |
| 167 | 148,736 | 16 | 101 / 113 | 5,326,608 | 23, 4, 23 | 4, 27, 9 | 6 | 104 | 0.31 |
| 179 | 341,760 | 32 | 108 / 120 | 8,010,000 | 50, 12, 34 | 9, 41, 10 | 10 | 184 | 0.50 |
| 197 | 413,952 | 32 | 116 / 128 | 11,293,128 | 60, 16, 48 | 11, 60, 5 | 15 | 230 | 0.68 |
| 227 | 549,632 | 32 | 129 / 141 | 16,025,208 | 87, 19, 77 | 14, 81, 18 | 26 | 339 | 0.99 |
| 233 | 868,608 | 48 | 132 / 144 | 22,692,384 | 133, 30, 120 | 24, 116, 21 | 38 | 507 | 1.50 |
| 251 | 1,344,000 | 64 | 140 / 152 | 32,634,000 | 228, 47, 204 | 36, 214, 29 | 70 | 834 | 2.43 |
| 269 | 1,157,760 | 48 | 148 / 160 | 34,081,560 | 206, 41, 208 | 33, 231, 17 | 78 | 792 | 2.49 |
| 293 | 1,373,568 | 48 | 158 / 170 | 42,838,152 | 247, 49, 201 | 39, 266, 21 | 96 | 920 | 2.89 |
| 311 | 2,063,360 | 64 | 166 / 178 | 61,804,080 | 369, 76, 402 | 61, 330, 34 | 195 | 1387 | 4.27 |
| 347 | 1,284,352 | 32 | 181 / 193 | 53,461,152 | 265, 46, 264 | 36, 303, 76 | 228 | 1102 | 3.38 |
| 359 | 2,749,440 | 64 | 187 / 199 | 84,416,400 | 491, 107, 367 | 72, 596, 82 | 397 | 1935 | 5.22 |
| 383 | 3,129,344 | 64 | 197 / 209 | 98,721,024 | 612, 119, 525 | 89, 719, 101 | 515 | 2365 | 6.51 |
| 401 | 6,003,200 | 112 | 206 / 218 | 182,186,400 | 1140, 203, 1167 | 167, 1527, 60 | 970 | 4610 | 11.95 |
| 419 | 3,745,280 | 64 | 213 / 225 | 128,685,480 | 713, 144, 774 | 111, 1132, 48 | 801 | 3120 | 8.26 |

No resolvent vanishes in any of them. `d = 401` has the largest group so far
(`h+ = 112`). The 197 and 419 vectors agree with the stored ones to 5e-118 and
5e-225. Power laws fitted to these runs ("misfit" is the largest ratio between a
run and the fit):

| Quantity | in `d` alone | in `n` and `d` |
| --- | --- | --- |
| classes `n` | `d^2.9`, misfit 1.9 (the class number) | |
| digits needed | `2.3 d^0.75`, misfit 1.05 | |
| integrals per special value | `d^0.34`, misfit 1.4 | |
| wall time | `d^3.0` (`d^3.3` for `d >= 131`), misfit 1.8 | `n^0.86 d^0.53`, misfit 1.3 |
| CPU time | `d^3.0` (`d^3.25` for `d >= 131`), misfit 1.7 | `n^0.80 d^0.70`, misfit 1.3; 5.3 to 9.5 ms per class |
| class group | `d^3.1` | `n^0.96 d^0.33`, misfit 1.2 |
| integral kernels, GPU-seconds | `d^4.75` (`d^5.1` for `d >= 131`), misfit 1.7 | per integral `digits^2.3` to `digits^2.5` |

In this range a run costs about `d^3`, close to linear in the number of classes:
the class group, the keys and the preparation of the integrals are exact
arithmetic in Python at a few milliseconds per class, and they are most of the
time. The integrals have the higher exponent, close to `d^5` (`n` times `d^0.34`
integrals per value times `digits^2.3`); their share of the second pass rises from
2% at `d = 71` to 62% at `d = 419` on one GPU. With schoolbook products and a
number of terms proportional to the digits the exponent per integral tends to 3,
so the asymptotic cost of this code is nearer `d^5.5`.

The server was shared and at times oversubscribed, so the wall times carry that
noise. Not covered: composite `d` and primes `d = 1 mod 3`, where the keys and the
other label orbits add cost; anything above 419 in this configuration; more than
one GPU or 16 processes.

These runs predate the conjugation step (step 1 above), which halves the special
values and lets the code pick the cheaper lattice of each pair. Before and after
on 16 processes and one MI325X (3 December 2026), kernels already compiled,
seconds:

| d | special values | integrals | kernels, GPU-s | second pass | wall |
| --- | --- | --- | --- | --- | --- |
| 197 | 206,976 to 103,488 | 11,293,128 to 1,261,260 | 15.9 to 1.7 | 82 to 40 | 204 to 135 |
| 251 | 672,000 to 336,000 | 32,634,000 to 4,693,500 | 75.7 to 10.1 | 256 to 137 | 712 to 522 |

The vectors agree with the stored ones to the stored digits. The class group and
the keys are unchanged (250 of the 522 s at `d = 251`), so the wall time falls
by 1.4 to 1.5 times here. On the CPU path `d = 101` went from 543 s to 151 s on
14 processes of another machine. The fits above were not redone: the integral
counts and the point where the integrals take over describe the older runs.

### GPU kernel

The worker processes do the exact part of each special value and hand over its
integrals as pairs `(y, b)`, 55 per value on average in the runs above (12 to 14
with the conjugation step). One process per GPU runs
them in batches, one GPU thread per integral. The arithmetic (`gpu/mpgpu.h`) is a
floating-point number of `NL` 32-bit limbs using integer operations only, so the
CPU build and the GPU build give the same bits. `NL` is fixed at compile time from
the working precision; the library is compiled by `hipcc` when a new `NL` is first
needed (13 to 90 s) and kept. A value whose integrals lose too many bits goes back
to the CPU path.

One GPU of the server described in the README against the CPU path (Python driving
MPFR) on one logical core, integrals of `d = 197` re-evaluated at each precision:

| digits | limbs | CPU, ms per integral | one GPU, integrals per second | one GPU in CPU processes |
| --- | --- | --- | --- | --- |
| 30 | 6 | 0.19 | 5,550,000 | 1055 |
| 60 | 10 | 0.32 | 2,840,000 | 901 |
| 125 | 16 | 0.68 | 864,000 | 589 |
| 250 | 30 | 1.46 | 149,000 | 218 |
| 500 | 56 | 5.2 | 9,300 | 48 |

What this does and does not buy:

- At `d = 197` the special values go from 159 s to 13 to 20 s, the whole run from
  581 s to 422 s (1.4 times) while everything after the values was CPU work,
  most of it on one core (next section).
- At `d = 419` the 128.7 million integrals took 296 s on four GPUs. On the CPU
  path they are estimated at 46 core-hours, about 22 minutes on the same 128
  processes (not run).
- The advantage falls with precision. The product is the schoolbook one; nothing
  has been tuned for large `NL`.
- A C loop on MPFR for the CPU path was not written; it might gain up to a factor
  of two on the CPU side of the comparison.

### Algebra on the device

With `--gpus`, everything after the special values runs on the first GPU of the
list (`gpu/qa.cpp`, `gpu/qalg.py`; `--cpu-algebra` switches it off). A process of
its own holds the arrays on the device: the resolvents of the base orbit at both
places and the products `W`. The main process sends index tables and gets back
flags and counts. The kernels are: a small matrix along one axis of an array
(the group transform, the change between values and coordinates in `Z[zeta_m]`,
and the projector, its square and the traces `tr Pi D_p`, which are the same
operation); products picked by index; rounding to `O_K`; the step
`G(t) = W'(t) G(c) G(s) / Z'`; division; gather and scatter. One block per Galois
orbit of characters, all orbits of one order in one call. The linear pass of
step 5 goes level by level in the number of cyclic factors a character lives on;
what it does not reach goes to the search on the CPU as before.

The rounding on the device is the one of `okround.py`, with numbers three times
as wide for the lattice step, and with one accuracy and one bound on the
conjugate per call (the largest of its coordinates) instead of one per
coordinate. The test for uniqueness is the same and is made for that pair, so
the device can ask for more digits where the CPU path would not. It did not in
any run.

The same source in three builds, on one GPU:

| | HIP (`hipcc`) | OpenMP target offload (`clang++`) | CPU threads (`g++`) |
| --- | --- | --- | --- |
| integrals per second, 125 digits | 849,000 | 1,029,000 | 1,480 per thread |
| integrals per second, 226 digits | 229,000 | 277,000 | |
| algebra kernels at `d = 197` | 1.0 s | 0.7 s | 3.1 s on 32 threads, 82 s on one |
| compiling the integral kernel, 16 and 26 limbs | 140 s, 65 s | 380 s, 456 s | |
| results | | same bits as HIP | same vector |

What this does and does not buy:

- The GPU is still idle most of the time. The kernels of the algebra need 9 s at
  `d = 421`, and in the complete `d = 197` run the device worked 13 of 143 s.
  What is left is Python on the CPU: the class group, the keys, and preparing the
  integrals.
- For the algebra the gain is from compiled, batched, threaded code more than
  from the device: the CPU build on 32 threads does the `d = 197` kernels in
  3.1 s against 1.0 s. One GPU is worth about 80 to 115 such threads here,
  against about 570 for the integrals.
- The OpenMP build has run with one compiler (the clang 23 of the GPU vendor) on
  two kinds of GPU of that vendor.
  That it runs on another vendor's GPU follows from the source and has not been
  tested. It needs compiler flags found by trial (`OFFLOAD` in `gpu/qgpu.py`):
  with `--offload-arch` alone the integral kernel stops with a memory fault on
  the device. It is faster than the HIP build of the same loops and we have not
  found why.
- Of the 89 s at `d = 421`, about 50 are worker processes writing the values of
  the other label orbits out for the device, one number at a time.
- The device holds about six arrays of one complex number per class (0.84 GB
  each at `d = 421`).
- There are no separate tests of the single operations of the algebra; the test
  is that the vectors come out the same.

## Limits and open points

1. **No closed form.** The outputs are numerical vectors, not exact expressions,
   and the method gives no analytic formula for the SIC phases. The special
   functions converge at the real place of `K` where `eps > 1`; the SIC phases are
   the same algebraic numbers at the other place, and the crossing is done
   algebraically, through numbers in `O_K`.
2. **Non-vanishing.** Step 5 needs the non-zero resolvents to be connected by the
   product rule. This held in every run. Some resolvents do vanish (12 of 72 at
   `d = 9`, 768 at `d = 420`, 8,928 at `d = 421`) and the code routes around them.
   A wrong root choice would be caught by the final check; none occurred.

   Which ones vanish, as observed:
   - `d` prime and inert in `K` (`d = 2 mod 3`; 29 primes from 5 to 419): none.
   - `d` prime and split (`d = 1 mod 3`; 7, 13, 19, 31, 37, 43, 421): exactly the
     characters whose conductor is a proper divisor of `d` and which take the
     value -1 on the class of `(g)`, `g = 1 mod d`, `g < 0` at the place where
     `eps > 1` and `g > 0` at the other. That is half of the characters of smaller
     conductor, `h+ (d-1)/3 - h+/2` of them. Checked character by character at
     `d = 7, 13, 19, 31` and by count at 37, 43, 421. One primitive character
     vanishes in addition at `d = 13`.
   - `d` composite: resolvents vanish in 18 of the 46 dimensions run; not
     classified.

   So what the method needs is that primitive characters have non-zero
   resolvents, up to exceptions that leave the rest connected. We have no proof
   and no explanation of the pattern.
3. **The general search.** Characters are solved in a linear pass: each is its part
   on one cyclic factor times the rest. What that pass does not reach goes to a
   general search that is quadratic in the worst case. It was needed in some
   dimensions up to 60 (for example 31 and 49, under 3 s there) and in none of 197
   to 512. A large dimension where it is needed would not finish with this code.
4. **One multiplet per dimension.** The lattice is `O = Z[eps]`, the case written
   out by Radchenko and Wheeler. This gives one Galois multiplet of SICs per
   dimension: not the full list, and not the one of smallest degree when `Z[eps]`
   is not the maximal order. The stabiliser of the lattice is generated by `eps`,
   which acts on the labels as Zauner's matrix; the stored vectors for
   `d = 12, 21, 30, 39, 48, 57` have an order-3 symmetry of type `F_z`, not `F_a`
   (checked in double precision). Other quadratic forms, and with them the `F_a`
   solutions, are not implemented. `d = 3` is excluded (`K` degenerates).
5. **Reach.** Run so far: every `d` from 4 to 60, 18 primes from 71 to 401, and 197,
   198, 200, 419, 420, 421, 512. Nothing else has been tried. Without `--gpus` the base orbit runs on one
   core and is the largest single stage at `d = 419`, `421` and `512`; with it,
   the class group, the keys and the special values are. For scale: `d = 2000` has 115,200,000 classes and would
   need about 1,100 to 1,300 digits and 7.4e9 integrals.
6. **Prior work.** We compared against the following and did not find this route
   in them. This is not a literature review, and nobody in the field has
   confirmed that the route is new.
   - Appleby, Flammia, Kopp, arXiv:2501.03970, section 8: symmetric functions of
     the overlaps along Galois orbits, recognised in the ring class field by an
     integer-relation algorithm; about 10^5 digits at `d = 100`; described there
     as a heuristic.
   - Appleby, Bengtsson, Grassl, Harrison, McConnell, J. Math. Phys. 63, 112205
     (2022): the polynomial `prod (t - unit)` over `K`, coefficients recognised in
     `O_K`, precision at least twice the height.
   - The Radchenko-Wheeler manuscript itself: no computation of SICs.

   The ingredients are old (Lagrange resolvents; recognising elements of `O_K`
   from one embedding and a bound on the other). What is used here in addition is
   the lattice form of the reciprocity law, which makes every conjugate over `K`
   computable and keeps the invariants in `O_K (x) Z[zeta_m]` with small height.
   The manuscript is seven weeks old; unpublished work along the same line by its
   authors or others is possible.

## References

- Radchenko, Wheeler, arXiv:2609.21892 (September 2026): definition of the
  special values, twisted convolution identity.
- Radchenko, Wheeler, "Stark units for real quadratic fields and reciprocity
  laws", manuscript of 4 October 2026,
  <https://www.danrad.net/papers/stark-reciprocity.pdf>: reciprocity law
  (Corollary 1), unit-modulus conjugates (Proposition 7).
- Appleby, Flammia, Kopp, arXiv:2501.03970: SICs from the Shintani-Faddeev
  cocycle, ghost fiducials; arXiv:2609.39192: ghost SICs in all ranks.
- Bengtsson, Grassl, McConnell, J. Math. Phys. 66, 082202 (2025): state of
  the numerical and exact solutions.
- Appleby, Bengtsson, Grassl, Harrison, McConnell, J. Math. Phys.
  63, 112205 (2022): SICs from Stark units.
