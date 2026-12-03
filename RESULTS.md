# Results

One fiducial vector per dimension, in `results/sic_d.json` (`fiducial`: real and
imaginary parts as decimal strings; the other fields are run statistics).

Columns: `K = Q(sqrt((d+1)(d-3)))`; classes: order of the ray class group of
`Z[eps]` modulo `d` and both real places; special values computed (in these runs;
the code now computes half as many, see METHOD.md step 1); resolvents of
the base orbit that vanish; digits the worst rounding needed and digits used;
defect: largest violation of the projector and SIC equations found by
`resolvent.py` at working precision; check: largest `| |<psi|D_p psi>|^2 - 1/(d+1) |`
over all `d^2 - 1` displacements, computed by `verify.py` from the stored vector,
with the number of stored digits in brackets.

Wall time: `d = 4` to `60` on at most 64 processes, no GPU, precision chosen by the
script (six minutes for all 57). `d = 197`, `198`, `200`: one run at 125 digits;
finding that precision takes a first pass that is not included. `d = 419` to `512`:
both passes of `run.sh`, with the integrals on GPUs. The 18
primes from 71 to 401 (run 26 November 2026): both passes of `run.sh` on 16
processes and one GPU, which also does everything after the special values;
compiling the kernels is not included.

Hardware: the server described in the README. `d = 419` on 128 processes and 4 GPUs,
`420` on 96 and 2, `421` and `512` on 64 and 2; these three ran at the same time,
and `420` includes one failed attempt (about 28 minutes). The rows of 197,
198, 200, 419, 420, 421 and 512 are from before the algebra after the special
values ran on a GPU; it ran on one core. 197 and 419 were run again on 26
November on 16 processes and one GPU (3.8 and 52 minutes); the stored vectors are
the first ones.

| d | K | classes | special values | vanishing resolvents | digits needed / used | defect | check (digits) | wall time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Q(sqrt 5) | 4 | 3 | 0 | 13 / 30 | 6e-31 | 2e-23 (22) | 0.0 s |
| 5 | Q(sqrt 3) | 16 | 8 | 0 | 16 / 30 | 7e-31 | 6e-23 (22) | 0.0 s |
| 6 | Q(sqrt 21) | 12 | 14 | 0 | 16 / 30 | 1e-30 | 5e-23 (22) | 0.1 s |
| 7 | Q(sqrt 2) | 24 | 16 | 3 | 18 / 30 | 7e-31 | 5e-23 (22) | 0.1 s |
| 8 | Q(sqrt 5) | 32 | 22 | 1 | 19 / 30 | 5e-31 | 6e-23 (22) | 0.1 s |
| 9 | Q(sqrt 15) | 72 | 56 | 12 | 21 / 30 | 1e-30 | 4e-23 (22) | 0.3 s |
| 10 | Q(sqrt 77) | 48 | 34 | 0 | 20 / 30 | 1e-30 | 5e-23 (22) | 0.2 s |
| 11 | Q(sqrt 6) | 160 | 80 | 0 | 23 / 32 | 2e-32 | 4e-25 (24) | 0.4 s |
| 12 | Q(sqrt 13) | 48 | 50 | 9 | 22 / 30 | 1e-30 | 4e-23 (22) | 0.4 s |
| 13 | Q(sqrt 35) | 192 | 112 | 15 | 24 / 33 | 2e-33 | 2e-26 (25) | 0.8 s |
| 14 | Q(sqrt 165) | 144 | 132 | 0 | 24 / 32 | 1e-29 | 5e-25 (24) | 0.9 s |
| 15 | Q(sqrt 3) | 192 | 152 | 2 | 25 / 34 | 2e-34 | 4e-27 (26) | 1.1 s |
| 16 | Q(sqrt 221) | 256 | 172 | 16 | 26 / 34 | 2e-34 | 5e-27 (26) | 1.3 s |
| 17 | Q(sqrt 7) | 384 | 192 | 0 | 27 / 37 | 4e-37 | 3e-30 (29) | 1.5 s |
| 18 | Q(sqrt 285) | 216 | 220 | 16 | 26 / 34 | 2e-33 | 3e-27 (26) | 1.9 s |
| 19 | Q(sqrt 5) | 432 | 240 | 22 | 28 / 37 | 3e-36 | 4e-30 (29) | 2.1 s |
| 20 | Q(sqrt 357) | 384 | 268 | 0 | 28 / 37 | 2e-37 | 4e-30 (29) | 1.2 s |
| 21 | Q(sqrt 11) | 576 | 592 | 0 | 29 / 38 | 9e-38 | 4e-31 (30) | 2.3 s |
| 22 | Q(sqrt 437) | 240 | 162 | 0 | 29 / 37 | 2e-37 | 4e-30 (29) | 2.1 s |
| 23 | Q(sqrt 30) | 1,408 | 704 | 0 | 32 / 42 | 8e-42 | 4e-35 (34) | 1.4 s |
| 24 | Q(sqrt 21) | 384 | 388 | 15 | 31 / 38 | 5e-37 | 4e-31 (30) | 2.1 s |
| 25 | Q(sqrt 143) | 800 | 416 | 16 | 32 / 40 | 7e-39 | 3e-33 (32) | 1.3 s |
| 26 | Q(sqrt 69) | 864 | 678 | 0 | 32 / 40 | 1e-39 | 5e-33 (32) | 2.3 s |
| 27 | Q(sqrt 42) | 1,296 | 976 | 48 | 33 / 42 | 8e-42 | 3e-35 (34) | 2.7 s |
| 28 | Q(sqrt 29) | 576 | 524 | 0 | 32 / 39 | 3e-39 | 4e-32 (31) | 2.6 s |
| 29 | Q(sqrt 195) | 2,240 | 1,120 | 0 | 35 / 45 | 7e-45 | 3e-38 (37) | 2.1 s |
| 30 | Q(sqrt 93) | 864 | 906 | 24 | 33 / 42 | 3e-42 | 4e-35 (34) | 3.3 s |
| 31 | Q(sqrt 14) | 2,400 | 1,280 | 76 | 36 / 45 | 1e-44 | 4e-38 (37) | 3.3 s |
| 32 | Q(sqrt 957) | 1,024 | 684 | 0 | 35 / 42 | 4e-42 | 3e-35 (34) | 2.7 s |
| 33 | Q(sqrt 255) | 1,920 | 1,456 | 0 | 36 / 45 | 4e-45 | 3e-38 (37) | 3.7 s |
| 34 | Q(sqrt 1085) | 1,152 | 772 | 0 | 36 / 44 | 3e-43 | 3e-37 (36) | 2.1 s |
| 35 | Q(sqrt 2) | 2,304 | 1,632 | 0 | 38 / 45 | 3e-42 | 3e-38 (37) | 5.2 s |
| 36 | Q(sqrt 1221) | 1,728 | 1,736 | 176 | 37 / 44 | 2e-43 | 3e-37 (36) | 6.9 s |
| 37 | Q(sqrt 323) | 3,456 | 1,824 | 92 | 39 / 47 | 1e-45 | 3e-40 (39) | 4.5 s |
| 38 | Q(sqrt 1365) | 2,592 | 1,928 | 0 | 39 / 46 | 3e-45 | 3e-39 (38) | 6.0 s |
| 39 | Q(sqrt 10) | 2,304 | 2,032 | 0 | 39 / 45 | 5e-44 | 3e-38 (37) | 7.4 s |
| 40 | Q(sqrt 1517) | 1,536 | 1,068 | 0 | 39 / 45 | 2e-45 | 3e-38 (37) | 4.5 s |
| 41 | Q(sqrt 399) | 8,960 | 4,480 | 0 | 43 / 51 | 2e-50 | 2e-44 (43) | 6.9 s |
| 42 | Q(sqrt 1677) | 1,728 | 2,360 | 0 | 40 / 45 | 6e-45 | 3e-38 (37) | 11.0 s |
| 43 | Q(sqrt 110) | 4,704 | 2,464 | 108 | 43 / 49 | 7e-48 | 2e-42 (41) | 6.2 s |
| 44 | Q(sqrt 205) | 3,840 | 2,584 | 0 | 42 / 49 | 3e-48 | 3e-42 (41) | 7.0 s |
| 45 | Q(sqrt 483) | 3,456 | 2,704 | 32 | 42 / 47 | 6e-47 | 3e-40 (39) | 9.4 s |
| 46 | Q(sqrt 2021) | 3,168 | 2,118 | 2 | 43 / 50 | 9e-50 | 2e-43 (42) | 5.9 s |
| 47 | Q(sqrt 33) | 5,888 | 2,944 | 0 | 45 / 51 | 3e-50 | 3e-44 (43) | 5.9 s |
| 48 | Q(sqrt 5) | 3,072 | 3,080 | 64 | 44 / 47 | 1e-45 | 3e-40 (39) | 12.3 s |
| 49 | Q(sqrt 23) | 7,056 | 4,800 | 72 | 46 / 50 | 8e-49 | 3e-43 (42) | 17.7 s |
| 50 | Q(sqrt 2397) | 2,400 | 1,668 | 0 | 44 / 48 | 8e-47 | 2e-41 (40) | 5.6 s |
| 51 | Q(sqrt 39) | 9,216 | 6,944 | 0 | 46 / 52 | 2e-51 | 2e-45 (44) | 16.4 s |
| 52 | Q(sqrt 53) | 3,456 | 2,706 | 0 | 46 / 48 | 2e-47 | 2e-41 (40) | 12.0 s |
| 53 | Q(sqrt 3) | 11,232 | 5,616 | 0 | 48 / 54 | 1e-52 | 2e-47 (46) | 9.8 s |
| 54 | Q(sqrt 2805) | 3,888 | 3,896 | 0 | 46 / 49 | 3e-48 | 3e-42 (41) | 15.0 s |
| 55 | Q(sqrt 182) | 7,680 | 4,032 | 0 | 49 / 52 | 2e-51 | 2e-45 (44) | 10.7 s |
| 56 | Q(sqrt 3021) | 6,912 | 6,276 | 0 | 48 / 51 | 7e-51 | 2e-44 (43) | 28.7 s |
| 57 | Q(sqrt 87) | 7,776 | 6,504 | 0 | 49 / 51 | 7e-51 | 2e-44 (43) | 24.5 s |
| 58 | Q(sqrt 3245) | 6,720 | 4,488 | 2 | 50 / 53 | 4e-52 | 2e-46 (45) | 10.2 s |
| 59 | Q(sqrt 210) | 18,560 | 9,280 | 0 | 52 / 56 | 7e-55 | 2e-49 (48) | 16.4 s |
| 60 | Q(sqrt 3477) | 4,608 | 4,808 | 64 | 49 / 50 | 1e-49 | 2e-43 (42) | 21.7 s |
| 71 | Q(sqrt 34) | 26,880 | 13,440 | 0 | 58 / 70 | 9e-69 | 2e-63 (62) | 20 s; 16 processes, 1 GPU |
| 83 | Q(sqrt 105) | 36,736 | 18,368 | 0 | 63 / 75 | 1e-73 | 1e-68 (67) | 27 s; 16 processes, 1 GPU |
| 101 | Q(sqrt 51) | 81,600 | 40,800 | 0 | 72 / 84 | 3e-82 | 1e-77 (76) | 43 s; 16 processes, 1 GPU |
| 113 | Q(sqrt 3135) | 68,096 | 34,048 | 0 | 77 / 89 | 1e-86 | 1e-82 (81) | 38 s; 16 processes, 1 GPU |
| 131 | Q(sqrt 66) | 183,040 | 91,520 | 0 | 86 / 98 | 1e-96 | 1e-91 (90) | 104 s; 16 processes, 1 GPU |
| 149 | Q(sqrt 219) | 236,800 | 118,400 | 0 | 94 / 106 | 3e-104 | 1e-99 (98) | 117 s; 16 processes, 1 GPU |
| 167 | Q(sqrt 1722) | 148,736 | 74,368 | 0 | 101 / 113 | 2e-111 | 1e-106 (105) | 104 s; 16 processes, 1 GPU |
| 179 | Q(sqrt 55) | 341,760 | 170,880 | 0 | 108 / 120 | 8e-119 | 1e-113 (112) | 184 s; 16 processes, 1 GPU |
| 197 | Q(sqrt 1067) | 413,952 | 206,976 | 0 | 116 / 125 | 1e-122 | 8e-119 (117) | 581 s; 64 processes (422 s with 4 GPUs) |
| 198 | Q(sqrt 38805) | 155,520 | 156,840 | 0 | 114 / 125 | 1e-123 | 7e-119 (117) | 1000 s; 64 processes |
| 200 | Q(sqrt 39597) | 192,000 | 133,340 | 0 | 115 / 125 | 3e-123 | 1e-118 (117) | 793 s; 64 processes |
| 227 | Q(sqrt 798) | 549,632 | 274,816 | 0 | 129 / 141 | 3e-139 | 6e-135 (133) | 339 s; 16 processes, 1 GPU |
| 233 | Q(sqrt 1495) | 868,608 | 434,304 | 0 | 132 / 144 | 4e-142 | 6e-138 (136) | 507 s; 16 processes, 1 GPU |
| 251 | Q(sqrt 434) | 1,344,000 | 672,000 | 0 | 140 / 152 | 2e-149 | 6e-146 (144) | 834 s; 16 processes, 1 GPU |
| 269 | Q(sqrt 1995) | 1,157,760 | 578,880 | 0 | 148 / 160 | 8e-158 | 5e-154 (152) | 792 s; 16 processes, 1 GPU |
| 293 | Q(sqrt 435) | 1,373,568 | 686,784 | 0 | 158 / 170 | 7e-168 | 4e-164 (162) | 920 s; 16 processes, 1 GPU |
| 311 | Q(sqrt 6006) | 2,063,360 | 1,031,680 | 0 | 166 / 178 | 6e-176 | 3e-172 (170) | 1387 s; 16 processes, 1 GPU |
| 347 | Q(sqrt 7482) | 1,284,352 | 642,176 | 0 | 181 / 193 | 3e-190 | 3e-187 (185) | 1102 s; 16 processes, 1 GPU |
| 359 | Q(sqrt 890) | 2,749,440 | 1,374,720 | 0 | 187 / 199 | 6e-196 | 3e-193 (191) | 1935 s; 16 processes, 1 GPU |
| 383 | Q(sqrt 570) | 3,129,344 | 1,564,672 | 0 | 197 / 209 | 1e-205 | 4e-203 (201) | 2365 s; 16 processes, 1 GPU |
| 401 | Q(sqrt 39999) | 6,003,200 | 3,001,600 | 0 | 206 / 218 | 4e-216 | 3e-212 (210) | 4610 s; 16 processes, 1 GPU |
| 419 | Q(sqrt 2730) | 3,745,280 | 1,872,640 | 0 | 213 / 225 | 1e-222 | 2e-219 (217) | 75 min; 128 processes, 4 GPUs |
| 420 | Q(sqrt 175557) | 995,328 | 1,411,248 | 768 | 210 / 222 | 2e-219 | 2e-216 (214) | 150 min, one failed attempt included; 96 processes, 2 GPUs |
| 421 | Q(sqrt 44099) | 3,763,200 | 1,890,560 | 8,928 | 214 / 226 | 1e-223 | 2e-220 (218) | 89 min; 64 processes, 2 GPUs |
| 512 | Q(sqrt 29013) | 2,359,296 | 1,572,876 | 0 | 251 / 263 | 5e-260 | 1e-257 (255) | 80 min; 64 processes, 2 GPUs |
