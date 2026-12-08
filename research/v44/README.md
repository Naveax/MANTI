# UACG V44 — exact rational affine DAG

Research prototype. V34 archive 28/28 and V43 archive 48/48 hashes verified before copying headers. `graph44.hpp` integrates V34 compact rational (16-byte inline or GMP fallback) with a V43 integer recurrence bridge and exact 3D affine transforms (3x4 rational matrix, row-major). All graph buffers use one representation per instance; a rational-to-integer bridge validates denominators and converts to/from the existing V43 graph. Generic graph supports exact elementwise +,-,*,/, matrix composition, and floor integer recurrence. Dead nodes are pruned. Consecutive affine nodes are fused only when the preceding output has a single live consumer and is not requested as output. Composition B*A preserves exact rational semantics, not floating point rounding semantics. Composed matrices are independently cached. Shared immutable buffer handles are committed only after successful evaluation. Concurrent calls to the same instance are unsupported. Resource limits, cross-node packed SIMD buffers, physics integration and GPU execution are not implemented.

## Reproduce
```sh
for f in test44 bench44 fraction44 auto_test44; do g++ -O3 -march=x86-64-v3 -std=c++17 "$f.cpp" -lgmpxx -lgmp -o "$f"; done
./test44
python fraction44.py
for s in 4402 4403 4404; do ./bench44 "$s" > bench$s.csv 2> bench$s.log; done
python select44.py
g++ -O3 -march=x86-64-v3 -std=c++17 public44.cpp -lgmpxx -lgmp -o public44
for s in 4411 4412; do ./public44 "$s" > public$s.csv 2> public$s.log; done
python select44.py --final
g++ -O3 -march=x86-64-v3 -std=c++17 auto_test44.cpp -lgmpxx -lgmp -o auto_test44
./auto_test44
g++ -O1 -g -march=x86-64-v3 -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer test44.cpp -lgmpxx -lgmp -o test44_san
ASAN_OPTIONS=detect_leaks=1 ./test44_san
```

## Results
AMD EPYC 9V74, 4-core CPU quota, single-thread graph. 54 scenarios (3 profiles x 2 point counts x 3 depths x 3 update kinds) in each of three seeds, 5 randomized-order timings per method; median measured for run plus output export. Same inputs and cache reset per candidate. 32/54 compact rational scenarios exceed fastest of fused/unfused GMP by >=5% on all three seeds; max minimum speedup 2.850239x. Fusion alone 21/54 accepted, max minimum 5.418901x. For 512 points, 8 matrices, integer point update: 445440/104064/52032 inline vector bytes (unfused GMP/fused GMP/fused compact). Excludes heap allocation, vector headers, handles, topology, allocator and peak temporary storage; not RSS. 8/18 shapes accepted across all 3 update modes before public API validation. Two additional seeds including explicit input range checks: 3/8 retained. Final opt-in selected shapes: (integer,64,1), (integer,64,8), (fraction,64,1). Unknown bounded geometry profile uses fused GMP; general graphs use Graph<Q>. Performance profile only for measured host and distributions, no universal optimum. Input bounds conservative, can reject legitimate values outside profile. The compact representation handles large values exactly but was slower for tested wide workloads.

Correctness: 288 mixed-DAG frames, 89862 value comparisons, 48 rollback tests, fanout protection. Independent Python Fraction: 540 cases across 135 widths, 3240 value comparisons; digit limit disabled for trusted generated data. Benchmarks 1399680 + 253440 comparisons (repeated values). Final API 48 frames, 41472 value comparisons, 12 range rejection/rollback checks. Total 1787694 comparisons, no mismatch. Sanitizer rerun excluded from count. ASan/UBSan passed for mixed graph test, no TSan. No physical GPU, nvcc or nvidia-smi available in container; inherited CUDA sources not compiled or run. No energy or RSS measurements.
