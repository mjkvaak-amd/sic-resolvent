# An algorithm for computing SIC-POVM fiducial vectors

> **Disclaimer.** The code and the documents were generated with AI coding
> assistants. Every solution in `results/` is verified against the SIC equations by
> a separate script (`verify.py`).

Computes a Weyl-Heisenberg SIC-POVM fiducial vector for a dimension `d >= 4` from
special values of Faddeev's quantum dilogarithm, using the reciprocity law of
Radchenko and Wheeler (manuscript of 4 October 2026). No search and no
integer-relation step. The method is in [METHOD.md](METHOD.md).

## Results

82 dimensions: every `d` from 4 to 60, 18 primes from 71 to 401, and 197, 198, 200,
419, 420, 421, 512. Vectors are in `results/`, statistics and check values in
[RESULTS.md](RESULTS.md).

| d | ray classes | digits used | wall time | CPU processes + GPUs |
| --- | --- | --- | --- | --- |
| 101 | 81,600 | 84 | 43 s | 16 + 1 |
| 197 | 413,952 | 128 | 3.8 min | 16 + 1 |
| 198 | 155,520 | 125 | 16.7 min | 64 + 0 |
| 200 | 192,000 | 125 | 13.2 min | 64 + 0 |
| 251 | 1,344,000 | 152 | 14 min | 16 + 1 |
| 311 | 2,063,360 | 178 | 23 min | 16 + 1 |
| 401 | 6,003,200 | 218 | 77 min | 16 + 1 |
| 419 | 3,745,280 | 225 | 52 min | 16 + 1 |
| 420 | 995,328 | 222 | 150 min | 96 + 2 |
| 421 | 3,763,200 | 226 | 89 min | 64 + 2 |
| 512 | 2,359,296 | 263 | 80 min | 64 + 2 |

- Hardware: one shared server with 2 x AMD EPYC 9575F (128 cores, 256 threads), 3 TB
  of memory and AMD Instinct MI355X GPUs (ROCm; the OpenMP build with AMD clang 23).
  GPUs are optional.
- Also run from a fresh clone on an AMD Instinct MI325X (CPU path, HIP and OpenMP
  builds), with Python 3.10 and 3.12.
- 198, 200, 420, 421, 512 were timed with an older, slower version; 197 and 419 are
  re-runs (RESULTS.md).
- Cost over 20 primes `d = 2 mod 3` from 71 to 419: time about `d^3`, digits about
  `d^0.75`. The integrals grow like `d^5` and take over above `d = 420`.
- All timings here predate a change that halves the special values and cuts the
  integrals 7 to 9 times: `d = 197` from 204 s to 135 s, `d = 251` from 712 s to
  522 s, on 16 processes and one MI325X (METHOD.md).
- Composite `d` and primes `d = 1 mod 3` cost more.
- No claim that any of these dimensions is new.

## Use

    pip install -r requirements.txt       # mpmath, gmpy2, numpy; Python 3.10 or later

    python resolvent.py 23                 # a few seconds; writes out/sic_23.json
    python verify.py --dir out 23          # independent check of that vector

    ./run.sh 197 64                        # d = 197 on 64 processes, CPU only
    ./run.sh 419 128 0,1,2,3               # 128 processes and GPUs 0 to 3
    QG_KIND=omp ./run.sh 197 16 0          # kernels built for OpenMP target offload
    QG_KIND=cpu ./run.sh 59 8 0            # kernels built for CPU threads, no GPU

    python verify.py                       # re-check every vector in results/

Options are listed at the top of `resolvent.py`. A stopped run continues from `cache/`.

| `QG_KIND` | needs |
| --- | --- |
| `gpu` (default) | the ROCm SDK with the HIP headers (the runtime alone is not enough); `hipcc` on the path or in `HIPCC` |
| `omp` | a compiler with OpenMP target offload: `clang++`, or `OMPCXX`; flags in `QG_OFFLOAD` |
| `cpu` | `g++` with OpenMP, or `CXX` |

## Files

| | |
| --- | --- |
| `resolvent.py` | the construction |
| `qdl.py` | exact arithmetic in the quadratic field, lattices, the special values |
| `okround.py` | rounding to an integer of the field |
| `gpu/` | multi-precision kernels (HIP, OpenMP offload or CPU threads), tests, benchmarks |
| `verify.py` | independent check of fiducial vectors |
| `test_qdl.py` | the special values against identities of arXiv:2609.21892 |
| `run.sh` | one dimension in two passes |
| `results/` | the fiducial vectors |

## Limits

- Numerical vectors only: no exact expressions, one Galois multiplet per dimension.
- That it works in every dimension rests on two unrefereed statements of the
  manuscript and on an unproved non-vanishing condition (METHOD.md).
- Research code, run only for the dimensions listed.

## License

MIT, see [LICENSE](LICENSE).
