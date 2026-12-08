# UACG V21 — certified affine geometry composition and specialized CPU/CUDA source emission

V20 archive verified 19/19 SHA-256 entries. CPU-only research, no remote device changes, no GPU measurement. Existing source tree is preserved in the included V20 ZIP. This is a new research module; not a complete 3D renderer and not yet integrated with all V20 and earlier dispatchers.

## Reproduction
Requires Linux x86-64-v3 (AVX2), GCC C++17, Python and NumPy. Run from this directory:

```
g++ -O3 -march=x86-64-v3 -ffp-contract=off -fno-fast-math -std=c++17 -shared -fPIC geometry.cpp -o libgeom.so
OPENBLAS_NUM_THREADS=1 python bench.py
OPENBLAS_NUM_THREADS=1 python verify_dispatch.py
OPENBLAS_NUM_THREADS=1 python verify_codegen.py
```

All timing is on a virtualized AMD EPYC 9V74 CPU, using preallocated output. Randomized timing order, nine repetitions per seed for the main comparison, three independent seeds; 21 repetitions for codegen. Resident runtime excludes preparation, and the primary baseline is the faster of staged and fused C++ FP32/64 implementations. 40 workload types, seven candidates, 840 case-level benchmark correctness checks, 2,100 edge candidate checks and 12 rejection checks. A training winner is accepted only when it retains >=5% speedup on both independent seeds against the faster conventional baseline. Small differences and timing noise remain possible. No global optimum proof.

## Exact semantics
Input Nx3 FP32/FP64; transformations are 3x4 signed integer matrices with linear coefficients unscaled and translation expressed in units of 2^e, -20<=e<=20. Reference performs three multiplications and three additions in a fixed order for each coordinate per stage (no FMA). A conservative absolute-value bound proves every original intermediate exactly representable on the lattice and normal when nonzero; negative zero and nonfinite inputs rejected from integer path. Coefficients and translations are checked. Matrix composition is done with Python arbitrary-precision integers; additional bound checks prove composed signed accumulator safety, or composed FP exactness if used. Original values are preserved at the defined final output, not necessarily at each stage if intermediate values are externally observed. For composed integer execution original final result is known to fit the target FP significand, although the new evaluation may use larger integer intermediates. Zero output signs are positive under nearest rounding because the original final addition has +0 translation or exact cancellation. No fast-math, no FMA, nearest rounding assumed; FP flags and cross-device semantics not certified. Arbitrary real rotations, arbitrary floating matrices, general skinning, dynamic topology and nonlinear physics are outside this prototype. Off-grid/unsafe inputs retain native staged/fused reference-order candidates; dispatcher compares candidates against NumPy reference and uses NumPy fallback for special values or mismatch. Direct native Plan calls on NaNs are not promised bit-identical across compilers.

## Dispatch
`calibrate` explicitly measures validated immutable-input candidates. It considers expected repeat count, measured calibration cost, and two timing rounds. Expected repeat count is supplied by caller, not a guarantee of future workload. One-shot uses NumPy reference without tuning, which may be slower than optimized native. The repeated-plan API returns reusable output buffers; it is not concurrent and callers must not mutate internal buffers. Calibration overhead and construction are measured; no guarantee that every call improves. 32 scenarios in independent dispatch verification, including 32/64-stage signed-axis-permutation chains; 2,359,536 coordinate checks. 64-stage arbitrary shear chains were not claimed. Profiles are local to tested CPU and inputs; no GPU profile.

## Code generation
`codegen.emit` produces constant-specialized CPU/CUDA source for previously certified composed integer plans, removing zero coefficients and +/-1 multiplications. Eight `.cu` files in `generated/` were compiled as C++ host code (not CUDA) and tested against independent NumPy reference plus generic composed integer/float implementations. 18,874,584 coordinate checks. CUDA kernel source exists behind `__CUDACC__`; not compiled or executed with nvcc. CPU codegen is an independent candidate, not yet connected to the dispatcher. Compilation time must be amortized; codegen was not beneficial for every case. Caller must retain the certified representation, size and layout. No GPU correctness, latency or energy measurements.

Total output comparisons 356,811,216 (repeated values, not independent scenarios). All passed. The previous 85/100 preliminary plan coverage and 0/100 physical GPU acceptance are unchanged. Generated shared libraries are excluded from the archive; rebuild on target.
