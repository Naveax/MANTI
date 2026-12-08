# UACG V14 — dynamic exact integer storage and execution experiments

CPU research prototype, not a production renderer. V12 original archive retained and V13 source/results retained separately. No GPU, CUDA compilation or energy measurements in this round. Prior 85/100 preliminary coverage is not advanced to GPU acceptance. V14 does not integrate the new codec into V11 DAG or V12 wide runtime yet.

## Reproduce on Linux x86-64 little-endian (GCC, Python 3, NumPy)
```
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC generic.cpp -o libgeneric.so
cp libgeneric.so libdynamic.so
python bench.py
python strong.py
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC dynamic.cpp -o libdynamic.so
python final_test.py
python tune_test.py
```
The original first benchmark was run before typed_op was appended to generic.cpp; these additions do not change the semantics of the first benchmark. Timing may vary with code layout, machine and cache conditions. Logs/results are the actual recorded measurements. CPU: virtual AMD EPYC 9V74. Timings are medians, not GPU latency. Strong baseline uses narrowest standard typed inputs and output width adequate for exact result. Packed-resident output remains packed; conversion is excluded. SWAR addition stores one guard bit per input lane; repeated accumulation requires a larger proven lane width (not tested). No multiplication SWAR or arbitrary-width bit-sliced production runtime. Packing/unpacking each operation usually loses to standard vectorized CPU code. Bit-sliced addition tested for 1,2,4,8,16,32 bits without timing. Width bounds tested up to 131072-bit Python integers, not a new large-number GPU kernel.

## API
`codec.pack(a, block=128, base=True)` stores uint32 array in blocks (per block min and exact delta bit width). 16-byte little-endian header; 5-byte block header; raw fallback if compressed size >= raw. `codec.unpack` checks dimensions, bounds, malformed width, overflow, lengths, and padding; allocates only within max_values. This is not authenticated storage; valid-looking corruption can change values. No full model topology/texture coverage. Native C++ helpers assume caller-supplied buffer lengths and little-endian x86; do not pass untrusted raw pointers. `codec.tune(sample, objective='size'|'time', transfer_bytes_per_ms=..., reuse=...)` coarse grid and local refinement, measured native encode/decode, modeled transfer cost, raw candidate. `pack_plan` applies the chosen plan and preserves raw size fallback. Representative sample and transfer estimate are caller-supplied. No guarantee of global optimum or holdout latency improvement. `time` objective does not include Python wrapper allocations, real transfer, energy, or model compilation. No hardware-independent timing thresholds.

## Validation counts
bench.py 73,055,060 (including 6 invalid-format checks and 8,000 bounds); strong.py 570,426,112 repeated value comparisons; final_test.py 25,292,234 value comparisons plus 6 invalid-format checks; tune_test.py 1,966,185 held-out values. Total 670,739,597 counted checks/comparisons, not independent cases. Zero mismatches observed. 270 initial/refined training parameter candidates across six patterns. Fixed-point test is only exact dyadic reconstruction on 500 generated values, not full FP arithmetic equivalence. The specialized code is conditional on width and overflow-safe range, but added dispatch can regress generic encode speed. Retain both implementations as candidates; no performance claims for integrated GPU engine.
