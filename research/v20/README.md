# UACG V20 — sparse matrix calibration and exact dyadic grid execution

V19 archive manifest verified 20/20. CPU-only research extension; no CUDA or physical GPU/energy measurement. No modifications to remote computers. x86-64-v3 (AVX2) build. V19 AVX-512 VNNI candidates are used only when its own CPU detection permits them. This is not an integrated 3D renderer or universal compiler.

## Reproduce
Requires Python, NumPy, SciPy, GCC C++17, x86-64-v3. To enable V19 comparison, extract the included V19 ZIP into a sibling directory named `uacg_v19`, then build its libraries using its README. Without V19 the matrix benchmark works with NumPy/SciPy, but extra.py's wide fallback test requires V19.

```
g++ -O3 -march=x86-64-v3 -ffp-contract=off -fno-fast-math -std=c++17 -shared -fPIC kernels.cpp -o libv20.so
OPENBLAS_NUM_THREADS=1 python bench.py
OPENBLAS_NUM_THREADS=1 python extra.py
OPENBLAS_NUM_THREADS=1 python verify_grid.py
```

## Matrix
Unsigned matrices, uint32 input maximum, uint64 output. Conservative exact row-sum bound avoids overflow; 32-bit accumulator if proven safe, otherwise 64-bit. Vectorized row sum uses uint64 only if maximum row sum fits, otherwise Python integer fallback. Dense and CSR row kernels with variable column tile; NumPy, SciPy CSR and V19 native/SIMD baselines. 24 shape/density/bit scenarios, 1,944 candidate measurements; tiles 1–32 plus selected larger candidates through 128 as permitted by shape. Training dataset and two independent verification datasets. New candidate must beat each available conventional baseline by >=5% on both verification datasets to qualify; the shortlist consists of the three fastest new training candidates. Resident and construction-plus-compute are evaluated separately; full-cost result includes plan construction, not the offline search. No global optimum proof. `matrix_initial.json` is an earlier slower validation implementation. `matrix.json` is the final run; its 24,153,672 checks include repeated output comparisons and independent Python integer spot checks. Timing noise and virtualized CPU may affect small differences.

`dispatch.calibrate` explicitly measures a bounded candidate set on the given input; verifies outputs; includes measured calibration expense in projected savings and exposes a break-even estimate. Expected call counts are estimates, not actual repeated workload measurements. A one-shot path skips calibration, a zero result is handled separately, and uint64 bound overflow is delegated to V19 if available. Calibration incurs cost even if baseline selected; it cannot guarantee no slowdown. Plans contain private copies of input but mutable internal buffers and reused output arrays, not a concurrent/untrusted API. `prepared` is an internal trusted fast path. CSR indices are uint32; practical tested shapes are small.

## Dyadic grids
`grid_encode` verifies bit-exact round trip for finite FP16/32/64 values on a power-of-two lattice; exponent -20..20. Negative zero/nonfinite/non-grid values rejected; `affine_exact` falls back to the original NumPy sequence. Positive integer factors 1..1024; conservatively require every intermediate to fit exactly in target significand and exponent range. This supports `(x*a+y)*c`, not arbitrary expressions, not all floats, and not a replacement for floating point. Default IEEE nearest rounding assumed; no FP flag or cross-device guarantee. `GridPlan` preserves resident signed 8/16/32/64-bit integer inputs for FP32/64 with a fused C++ kernel returning FP32/64. Narrow signed 32-bit accumulator selected when bound permits, otherwise signed 64-bit (FP64). FP16 uses NumPy reference/fallback only. Storage savings exclude metadata, output, temporary preparation memory. Resident times exclude encoding; per-call conversion was slower. `extra_initial.json` demonstrates the initial slower 64-bit arithmetic kernel; `extra.json` is updated narrow accumulator kernel; `grid_verify.json` contains independent three-seed verification and explicit wider FP64 cases.

Final distinct experiment output comparisons: matrix 24,153,672; lattice/fallback 2,508,624; resident grid 7,193,254; dispatch 99,856; additional verification 19,071,054 = 53,026,460. Includes repeated values, not independent scenarios. 12 rejected invalid inputs in extra.py. No previous-version test rerun claimed. Archive excludes machine-specific compiled binaries; rebuild locally. No GPU acceptance or energy measurement; previous 85/100 preliminary coverage not reclassified.
