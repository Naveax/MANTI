# UACG V23 — dynamic four-influence geometry and exact ordered CPU execution

New independent dynamic deformation engine. V22 archive verified 15/15 entries and included unchanged. Supports static Nx3 FP32/64 positions, arbitrary four joint indices and weights per group, and changing Jx3x4 affine matrices. All four contributions are evaluated in the original ordered multiply/add sequence; no algebraic reassociation, FMA, or skipping zero weights. Repeated joint IDs and unused groups supported. One writer; static data are copied at construction; `result()` returns an independent snapshot. Changing geometry/weights requires rebuilding. Not a general physics solver or renderer.

## Reproduce
Linux x86-64-v3 (AVX2), C++17 GCC, Python/NumPy:
```
g++ -O3 -march=x86-64-v3 -ffp-contract=off -fno-fast-math -std=c++17 -shared -fPIC kernels.cpp -o libv23.so
OPENBLAS_NUM_THREADS=1 python verify.py
OPENBLAS_NUM_THREADS=1 python bench.py
OPENBLAS_NUM_THREADS=1 python materialize.py
```
`bench.py` builds four synthetic workloads, trains on one seed and tests on a different seed; randomized timing order, 5 training/7 evaluation frames per rate, medians. Comparison is with scalar dense original-order/group-order and direct AVX2 contiguous-group baselines from this version (not a direct V22 benchmark). Candidate selection explores 136 threshold/strategy combinations per scene, plus direct dense modes; chooses estimated minimum aggregate training time. Evaluation uses fixed trained policy; no claim of global optimum or guaranteed improvement. Fraction of joints is rounded to integer and nonzero benchmark rates use at least one joint. Hub test changes the central joint explicitly on first nonzero frame. Affected fraction averaged over evaluation frames; times medians; not interchangeable. Calibration, static construction, generation of new matrix input and snapshot copying excluded from resident timings. `materialize.py` includes update and output copy and reports construction costs separately, on independent seeds. No energy measurement. `initial_results.json` is initial scalar run; `simd_results.json` is intermediate AVX2 run; final results are `results.json`. Final statistics count repeated coordinate comparisons, not independent tests.

## Correctness contract
Finite input and results under a fixed FP environment (default rounding, no FTZ) are compared bitwise with ordered NumPy reference in tests. Nonfinite or conservatively overflow-risk inputs force ordered dense kernel, compared with same native baseline; cross-platform NaN payloads not promised. Static data, matrices, and cached state must not be mutated concurrently; no change of FP environment during lifetime. AVX2 candidate uses gathers and contiguous output; noncontiguous groups use scalar fallback. CSR reverse adjacency determines which vertex groups depend on changed joint matrices (byte comparison preserves signed zero); a dense fallback is selected by calibrated affected fraction. The no-op fast path is valid only for previously checked safe frame and identical matrix bytes. Conservative safety scan is repeated on changed frames. Some adaptive cases are slower than full calculation, particularly copying outputs and all-change; no universal speed guarantee. No source file encoding change or dynamic bit narrowing in this module.

## GPU candidate
`dynamic_cuda.cu` contains ordered FP32/FP64 kernels for change marking, group marking, dense, dirty group execution. It is a source-only candidate, uncompiled; host dispatch, GPU safety checks and correctness/energy benchmarks remain unimplemented. No CUDA toolchain or GPU in the current container. No remote device changes. Original 85/100 preliminary and 0/100 physical GPU acceptance unchanged.
