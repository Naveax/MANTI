# UACG V39 — contiguous wide lanes and signed arithmetic

V38 ZIP verified against all 21 SHA-256 manifest entries. Included unchanged as provenance.

## Implementation
- `wide39.hpp`: contiguous unsigned fields of any width 1–256, crossing 64-bit word boundaries. Packs fixed four-limb values without gaps between fields. Resident addition is a single GMP `mpn_add_n` over the packed limb array. A conservative per-batch bit bound prevents carry between independent fields; if the bound does not fit, reject before writing. Aliasing supported. A conservative bound can reject some actually safe sums. 0-bit constant elimination remains in earlier versions; this class does not implement zero-width storage. General multiplication/division of >64-bit packed lanes is not implemented.
- `signed39.hpp`: signed-magnitude wrapper around V38 unsigned packed multiplication and division; one sign bit per value. Truncating division toward zero; zero divisor rejected. Packed operations require magnitude and guard/product bounds to fit 64-bit lanes. Native signed 128-bit fallback for all int64 operands and separate arbitrary-size GMP signed multiplication/division functions. No automatic bridge from packed kernel to fallback, no signed remainder API, no live DAG integration.
- `choose.py` selects a width from train data only, constrained by total input/output array payload and choosing the smallest width within 3% of fastest training time. `policy.py` uses three additional strong-reference runs to qualify those fixed widths. `select39.py` is offline dispatch guidance, not native runtime integration. Only measured sizes and verified profiles are eligible for packed execution, with a matching pre-existing layout. Budget is array payload only, not a hard process memory cap; layout conversion costs excluded. Unknown >255 bit input requests indicate GMP fallback requires budget checking.

## Reproduction (Linux, x86-64-v3, GMP 64-bit limbs)
```
g++ -O3 -std=c++17 -march=x86-64-v3 test.cpp -lgmpxx -lgmp -o test
./test
g++ -O1 -g -std=c++17 -march=x86-64-v3 -fsanitize=address,undefined -fno-omit-frame-pointer test.cpp -lgmpxx -lgmp -o test_san
./test_san
g++ -O3 -std=c++17 -march=x86-64-v3 bench.cpp -lgmp -o bench
./bench 3901 > train.csv &
./bench 3902 > holdout.csv &
./bench 3903 > holdout2.csv &
wait
python choose.py
g++ -O3 -std=c++17 -march=x86-64-v3 strong.cpp -lgmp -o strong
./strong 3911 > strong1.csv
./strong 3912 > strong2.csv
./strong 3913 > strong3.csv
python policy.py
python select39.py
```

## Measured results
AMD EPYC 9V74 virtual CPU, four CPU quota, each benchmark process single-threaded. Initial three seeds ran concurrently (possible contention). 192 input widths 64–255; all valid physical widths b+1–256: 18,528 candidates per seed, 55,584 runs, 1,027 values; forced max operands. 7 recorded timings per kernel/candidate in randomized order; 9 correctness runs. Native baseline uses minimal whole-limb input and output layouts, including narrower inputs at 64/128/192 boundaries; GMP per-value baseline uses mpn_add_n. Initial 192/192 accepted against these references, maximum conservative 2.484x. Single-shot full conversion from identical typed input to typed output (allocation included) was slower in every candidate run; this is descriptive, not a multi-repeat calibration.

Stronger reference added explicit AVX2 SoA independent 64-bit limb carry arithmetic; selected widths frozen, 3 fresh sequential runs with 11 timed randomized repetitions per kernel. 384 size/width profiles (1,027 and 16,387 values); fastest of native, per-value GMP and AVX2 SoA in each run. 249/384 accepted at >=5% speedup in every run and <= native total array payload; 97/192 small and 152/192 large; 93 widths accepted at both sizes. 15 accepted size/width profiles use a larger-than-minimum width. Max min speedup 1.86784x (130-bit input, 131-bit lane, n=1027); total array payload 50,472 vs 73,944 bytes. Max accepted payload savings 48.43% (65-bit input, 66-bit lane, n=16387, 405600 vs 786576 bytes); speedup >=1.44978x. Timing noise, cache states and layout differences remain; no universal optimum or independent measurement after qualification. Different resident representations, full data conversion not included in strong test.

## Correctness
- 2,048 wide regression cases, 172,032 value comparisons against GMP and input roundtrips, 33,010 signed comparisons (including int64 extremes and selected million-bit GMP case), 258 rejected invalid/overflow cases; no mismatch. ASan+UBSan repeated successfully (not double-counted). Wide signed tests include truncation toward zero. The >64 GMP comparisons use GMP expressions as reference, not an independent arbitrary precision implementation.
- Initial sweep: 1,655,458,272 logical value comparisons, including 9 repeated output array comparisons per method; packed byte comparisons counted as logical lane checks. Strong sweep: 531,614,592 logical value comparisons. Total with regression: 2,187,277,906. Not independent cases.
- Offline policy: 1,537 decision checks.
- No CUDA/nvcc or target GPU measurements, no TSan, no RSS/energy. Signed wrapper not performance calibrated, no production or whole-engine performance claim. Full 64–255 input width coverage pertains to unsigned addition only. Wider than 256-bit fields use separate arbitrary precision paths, not an exhaustive performance search. Metadata excluded from payload. Initial reference benchmark had a harmless renamed-main return warning, fixed after measurement and rebuilt.
