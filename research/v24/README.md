# UACG V24 — grouped SoA + exact float bit codec

V23 manifest independently verified 19/19. Original archive preserved.

## Build / run (Linux x86-64, AVX2, Python 3.9+, NumPy)

```
g++ -O3 -std=c++17 -shared -fPIC -mavx2 -ffp-contract=off -fno-fast-math v23_kernels.cpp -o libv23.so
g++ -O3 -std=c++17 -shared -fPIC -mavx2 -ffp-contract=off -fno-fast-math grouped.cpp -o libv24.so
OPENBLAS_NUM_THREADS=1 python test_v24_gather.py
OPENBLAS_NUM_THREADS=1 python selector_test.py
python codec_bench.py
```

Final engine groups fixed coordinates by weight group; contiguous SoA SIMD loads; four ordered FP contributions with no reassociation/FMA; reverse joint-to-group dependency; scatter or inverse permutation gather into original output order; threshold fallback. Original V23 reference is unchanged. A separate initial prototype result (`results.json`) predates inverse gather; final results are `gather_results.json`. The selection experiment chooses a single engine/mode per workload from calibration, not a hot-swappable runtime backend. `selector_results.json` records a third seed test. All times include internal original-order output writes, not independent `result()` copies or setup. Setup samples are recorded separately. Five repetitions per rate, medians; environment shared/virtualized, CPU only. No GPU or energy measurement. Finite FP32/64 inputs tested, including signed zero/subnormal cases. Nonfinite/overflow-risk falls back to ordered scalar evaluation, but NaN arithmetic payload equality across implementations is not guaranteed/tested here. Static geometry and weights, single writer; input arrays must remain immutable. Additional storage is six coordinate arrays plus an inverse index (28 B per vertex FP32 / 52 B FP64 beyond V23's basic per-point arrays, excluding metadata and allocation overhead). AVX2 required. No runtime CPU feature dispatch.

Codec is separate, not integrated into SIMD deformation. XOR bit patterns against block base, remove common high/low bits, pack variable width, raw fallback. Preserves arbitrary IEEE bit patterns, including NaN payloads and negative zero. Header is counted, little endian only, 1D floats, block length 1..65535, caller-supplied allocation cap. No checksum/authentication, not a secure file container. Block size search measures 13 candidates, chooses smallest bytes then decode time. Python implementation currently slow on mixed blocks. No claim of render speed. 270 round trips and 5 malformed input rejections; no exhaustive corruption coverage.

Final benchmark: 990,916,080 coordinate comparisons and 450 independent small-frame tests. Initial exploratory run: 707,797,200 coordinate comparisons and 450 frames. Separate selector: 480 frame comparisons; six of six tested profiles faster in third seed run. Codec: 8,526,734 value comparisons, 270 round trips, 5 invalid payload rejections. Counts include repeated values, not independent test cases. See raw JSON and logs.
