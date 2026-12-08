# UACG V22 — certified dyadic transforms, quaternion subset, weighted affine deformation

Independent research module built on V21's affine composition principles. V21 archive verified 23/23 SHA-256 entries and included unchanged. No full renderer, no remote machine changes, no CUDA compiler or GPU available. V21/V20 and all previous dispatchers not fully unified.

## Reproduce
Linux x86-64-v3 (AVX2), GCC C++17, Python and NumPy:
```
g++ -O3 -march=x86-64-v3 -ffp-contract=off -fno-fast-math -std=c++17 -shared -fPIC kernels.cpp -o libv22.so
OPENBLAS_NUM_THREADS=1 python bench.py
OPENBLAS_NUM_THREADS=1 python verify.py
OPENBLAS_NUM_THREADS=1 python dispatch_test.py
```
`results.json` and `bench.log` were recorded before the fast blend certificate was added (original implementation in `engine_initial.py`); the final engine can reproduce the old blend path with `fast=False`. `verify_results.json` compares old and fast certificate build costs, plus randomized checks of chain certification. Timing is host CPU only, preallocated output, three seeds and nine randomized-order repetitions for main benchmark, seven for prep comparison. The strongest baseline is faster of staged/fused native FP for chains; blend baseline is ordered four-transform C++ loop. Acceptance: training winner retained >=5% speed advantage on all three seeds; build and calibration excluded from main kernel speed but recorded separately. No claim of global optimum.

## Semantics and limitations
Affine stage uses integer 3x4 numerator matrix, linear coefficient divided by 2^shift, translation in output grid units; q_{next}=Aq+t, exponent decreases by shift. Input grid exponent and stage shifts are user supplied. Signed integer coefficients limited to 31 magnitude bits, shift per stage <=30, output exponent >=-1022. Conservative proof bounds each intermediate product and sum, checks FP significand/exponent, rejects negative zero/nonfinite inputs and off-grid inputs in optimized path. Original reference is ordered multiply/add, no contraction. Final integer composition also requires signed accumulator bounds; composed float additionally checks coefficients and intermediates. Nearest rounding, no FTZ, nonzero values normal in optimized path; no cross-device guarantee. The immutable-input dispatcher validates candidates bytewise against NumPy reference and can fall back; direct native plans aren't intended for bit-identical NaN propagation. No simultaneous mutation/concurrent plan use.

Quaternion subset: integer quaternions with norm squared a power of two, converted to exact dyadic rotation matrix and tested against integer Hamilton product. General floating-point quaternion rotations, arbitrary rational matrices and general skinning with arbitrary joint indices not implemented. Weighted affine deformation: four shared joint transforms, nonnegative dyadic weights sum to one, each vertex belongs to one weight group. With certified exact intermediates, precombine matrices per group; fast certificate uses conservative bounds and int64 batched matmul, falls back to per-group certificate if conservative proof fails. Precomputation must repeat when inputs/matrices/weights change. Not a complete character animation system. Dynamic per-frame amortization not measured. Dispatcher explicitly calibrates immutable inputs and considers expected reuse, including preparation and calibration, but one-shot reference and selection overhead can be slower than best direct baseline. No energy measurement.

`cuda_candidate.cu` provides five specialized kernel candidates; uncompiled and untested on GPU, no host integration yet. Original 85/100 preliminary and 0/100 physical GPU acceptance unchanged.
