# UACG V38 — exact signed offset and independent packed arithmetic

V37 archive verified against all 28 SHA-256 manifest entries. V38 is a standalone experimental module, not integrated into live DAG storage. The included V37 ZIP preserves prior work.

## Implementation
- Signed addition/subtraction: each lane stores a nonnegative offset from a signed 128-bit origin. Complement of bounded RHS offsets prevents cross-lane borrow. Output offset bound and signed origin/top are checked before writing. Supports aliasing and partial final words. Throws on overflow; no automatic GMP conversion yet.
- Independent unsigned multiply: bit-decomposition, repeated lane selection and shift-add with a proven full-product bound. Unsigned division: restoring division with one guard bit, validated nonzero divisors, integer quotient (no remainder API). Width 64 with a 63-bit payload for division. All functions are C++17 word-level kernels; compiler auto-vectorization may occur, no new explicit AVX2 intrinsics.
- 0-bit constant elimination from previous versions is not changed. This module requires physical lane width 1–64. General signed multiplication/division, rational arithmetic, wide >64 lane payload, and live DAG integration remain unfinished.
- `policy.py` builds offline policy from calibration and holdouts. `select38.py` implements conservative dispatch guidance, measured sizes only, per-array payload budget, fallback for unknown sizes or nonresident data. It is not linked to the C++ kernel or existing DAG API. Division 1-bit is an identity with valid nonzero divisor; callers must validate inputs. For 4–8 bit division, LUT/native candidates are retained in the profile; dispatcher conservatively returns native. No claim of universal optimum.

## Reproduce
```sh
g++ -O3 -march=x86-64-v3 -std=c++17 bench.cpp -o bench
./bench 3801 > train.csv
./bench 3802 > holdout.csv
./bench 3803 > holdout2.csv
g++ -O3 -march=x86-64-v3 -std=c++17 strongdiv.cpp -o strongdiv
./strongdiv > strongdiv.csv
python policy.py
python select38.py
for f in test extra; do
  g++ -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=x86-64-v3 -std=c++17 "$f.cpp" -o "$f.san"
  ./"$f.san"
done
```

## Results and limitations
AMD EPYC 9V74 virtual CPU, cgroup quota 4, single-threaded benchmark. 5,056 width candidates per seed, 15,168 candidate runs, 158 operation/bit profiles. 4,099 elements per sweep; same data per width, randomized width order; 5 measured packed repetitions and 3 full conversions. Native type chosen to fit inputs/results, 7 timed repetitions. Full conversion starts from 64-bit input arrays and produces signed 128-bit output arrays; this is not an identical contract to the typed resident baseline, so the comparison is descriptive only. Strong division test includes a matching raw64-to-int128 output reference, LUT, direct division and memcpy for the identity case, shuffled ordering and 17 timed repetitions. Table construction time recorded separately. Two sizes (4,099 and 65,539), three seeds. No measured end-to-end win against matching raw reference in this division test.

Seven signed subtraction profiles retained (minimum speedup up to ~1.58x). No general independent multiply retained. Two division profiles retained versus strongest of LUT/native/identity: 2-bit input ~2.45x minimum across both sizes, 3-bit ~1.31x. 1-bit division is an identity, not a division speedup. No claim that 15.86x versus deliberately generic division is a useful optimized result. 143 native fallback profiles, five LUT-or-native profile labels, one identity, nine packed. Profile thresholds 5% and payload <= typed reference chosen for research, not global optimum. Timings exclude external preparation for resident modes.

621,736,320 main sweep value comparisons; 179,874,954 strong division comparisons; 1,087,728 initial regression and 105,025 extra regression comparisons. Repeated comparisons are not independent tests. ASan + UBSan ran successfully on both regression executables. 127 + 317 invalid input/overflow cases rejected. Initial regression repeated under sanitizers (not counted twice). Python dispatch test checks 5,056 combinations. GPU, energy, RSS, TSan and production integration not measured. Metadata excluded from reported payload bytes. No hard real-time or security claim.
