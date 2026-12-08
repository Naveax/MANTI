# UACG V25 — UC24 fused decode/affine CPU research

V24 archive preserved verbatim; its 20 manifest entries were verified before development. This is an independent SoA affine prototype, not yet an integration into V24's four-weight grouped skinning engine.

## Build / reproduce (Linux x86-64, AVX2, little endian)
Requires Python 3, NumPy, g++ with C++17 and AVX2. No GPU or external network needed.

```
g++ -std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -shared -fPIC fused.cpp -o libv25.so
OPENBLAS_NUM_THREADS=1 python bench.py
OPENBLAS_NUM_THREADS=1 python tune.py
python selector_test.py
```
For first prototype, compile `fused_v1.cpp` instead of `fused.cpp`, then run `bench.py` only; save results to a separate path. Its recorded measurements are `first_results.json` and `first_bench.log`. `engine.py` uses the final native library only. Do not load a library on a CPU without AVX2. The experimental low-level C ABI requires valid pointer/buffer lengths; use the checked Python wrapper for normal use. Single-writer/no concurrent close.

## Implementation
UC24 bit-exact codec, parser validates ranges, payload lengths, padding, trailing bytes and value limit. It copies the compressed streams, adds 16 bytes safety padding per stream, and prepares block descriptors. AVX2 gather and variable shifts decode eligible FP32/FP64 bit widths; scalar extraction supports remaining widths. Raw and constant blocks special-case. The fused kernel reads only current tiles, computes ordered 3x4 affine transform, writes final SoA output directly. Constant triples evaluated once per tile. Matrix math preserves ordered multiplies/adds; FMA and reassociation disabled. Arithmetic acceptance is for tested finite inputs/matrices and signed zero/subnormal cases, not a universal guarantee for NaN propagation/overflow or arbitrary rounding environments. Codec tests cover arbitrary FP bit patterns independently. No security fuzzing or sanitizer acceptance was completed.

`tune.py` scans all 84 block/tile combinations per each of 8 profiles; independent seeds evaluate fixed selected candidate. Selector favors native if any holdout speedup is under 1.05; only calibrated profiles at exactly 131077 points are selected, with a caller-provided workload label. Unknown profiles use native. It is not a general automatic classifier. Resident input benchmark includes output writes, excludes first encoding, parse, allocation, calibration and external copy. The benchmark compares same affine computation, not V24 grouped four-weight deformation. Profile is machine-specific and small timing differences can vary. `bench.py` uses preallocated arrays, `tune.py` additionally checks independent NumPy reference. `selector_test.py` tests changing matrices with fresh seeds.

## Recorded tests
V1 and final: each 306 codec cases, 210 math runs, 37,981,140 codec values, 113,336,208 affine values, 88 invalid byte streams rejected. Tune: 672 candidates, 314,584,800 values compared, 6 invalid wrapper uses rejected. Selector: 80 runs / 31,458,480 coordinates. All completed checks matched. Counts include repeated coordinates; not independent tests. No CUDA, energy, dynamic topology or full renderer acceptance. Scratch: fused avoids a full decoded 3*N*d staging array; current implementation reserves up to 96 KiB stack arrays (FP64) or 48 KiB FP32, plus descriptors, compressed copies, output and caller's memory. Native fallback may keep full input. Timing results in JSON, raw per-run times in first/final benchmark JSON.
