# UACG V43 — exact batch DAG and V42 integration

Research prototype. Parent V42 ZIP: 40/40 SHA-256 entries verified. All V42 headers and CUDA files copied verbatim. No CUDA compiler/device here; Nexowire NAVEAX offline, other device untouched. No physical GPU result or energy measurement.

## New implementation
`dag43.hpp`: topologically ordered vector DAG, signed arbitrary-precision GMP integer add/sub/mul/truncated division, exact floor recurrence x=(3*x+y)/4 rounded down. Prune dead nodes; fuse repeated recurrence only if predecessor has one live use and is not requested output, and y is unchanged. Exact order of per-stage rounding preserved. Native AVX2 and measured packed V42 narrow/wide plans used only for nonnegative recurrence; signed/unknown wide shapes use GMP. Generic Graph defaults to fused GMP; V42 backend explicit opt-in. Cache handles transactional, changed inputs and outputs tracked by exact vector comparison; unchanged branches skipped. No thread safety for concurrent graph calls, no live topology updates, no rational/geometry integration, no cross-node persistent packed buffers, no hard process memory ceiling. All public results stored as GMP vectors, format conversions included in measured update. Graph creation excluded. Output access returns const reference invalidated by subsequent updates; external copy/serialization not measured. LP64, AVX2, GCC, GMP 64-bit limbs required.

`auto43.hpp`: opt-in host profile for exact two independent equal-depth recurrence branches plus their sum; input bounds validated each call. Unknown shape uses fused incremental GMP. Profile only valid for measured host/workload; packed budget applies only to V42 packed candidates, not total graph memory. Input distribution and different budgets can change relative performance. No universal optimum claim.

## Reproduce
```
g++ -O3 -march=x86-64-v3 -std=c++17 test43.cpp -lgmpxx -lgmp -o test43
./test43
g++ -O3 -march=x86-64-v3 -std=c++17 bench43.cpp -lgmpxx -lgmp -o bench43
for s in 4304 4305 4306; do ./bench43 $s > bench$s.csv 2> bench$s.log; done
python select43.py
g++ -O3 -march=x86-64-v3 -std=c++17 public43.cpp -lgmpxx -lgmp -o public43
for s in 4311 4312; do ./public43 $s > public$s.csv 2> public$s.log; done
python finalize43.py
g++ -O3 -march=x86-64-v3 -std=c++17 auto_test.cpp -lgmpxx -lgmp -o auto_test
./auto_test
```
ASan/UBSan: compile both test43.cpp and auto_test.cpp using `-O1 -g -march=x86-64-v3 -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer`, link GMP as above. Run with `ASAN_OPTIONS=detect_leaks=1`.

## Results
AMD EPYC 9V74 container, 4-core quota, single-thread benchmark. 36 shapes (6 widths, 2 sizes, 3 depths), 3 update types, 3 seeds, 7 randomized-order median repeats per candidate, 5 paths. Baselines unfused GMP, fused GMP, fused incremental GMP; compare V42 full and incremental. 108 scenarios per seed; 69,754,608 repeated value comparisons in final benchmark. Initial bench4301–4303 and summary.csv retained but excluded from final acceptance because incremental GMP baseline absent. Strong final benchmark: 20/36 partial and 23/36 full-change shapes meet >=5% V42 incremental over incremental GMP across all three seeds. 23 training candidates, 19 survive both holdouts and both update types. Public API adds bound checks; 17/19 survive two new seeds and both update types, min gain maximum 4.9244x. Two public runs: 4,761,612 comparisons. Generic regression: 480 updates, 3,096,000 values, 120 rollback cases, 3 invalid graphs, 1 fan-out barrier check. Final selector: 108 updates, 830,412 values, 36 invalid inputs. Sum of these final counted value comparisons 78,442,632, no mismatch. Repeated values, not independent cases; sanitizer reruns and initial benchmark excluded. ASan/UBSan passed, TSan not run. Timing is median, not statistical confidence bound; no external optimal typed SIMD DAG baseline, no total RSS or power measurement. GPU source inherited unchanged from V42, uncompiled/unrun here.
