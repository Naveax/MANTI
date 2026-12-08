# UACG V45 — nonlinear rational physics and parallel DAG

V44 archive manifest: 42/42 SHA-256 verified. This version extends graph44 into graph45, preserving the exact rational/affine/integer bridge and transactional cache. A new Physics node implements independent unit-mass Duffing oscillators with a cubic restoring force and damping. State is interleaved x,v; parameter vector is [k,c,d,h]. One semi-implicit Euler step is v'=v-h*(k*x+c*x^3+d*v), x'=x+h*v'. Exact arithmetic for the discrete formula, NOT an exact solution of the continuous ODE, no stability guarantee. No collisions, constraints or interparticle interactions. Horner-style force evaluation uses exact rational distributivity. Parallel OpenMP loops process disjoint state pairs, affine point triples and elementwise outputs; exception capture prevents publishing partial caches. Composition and graph scheduling remain serial; simultaneous calls on the same graph are unsupported.

## Reproduce (Linux LP64, GMP development, GCC with OpenMP)
```sh
for f in regression45 test45 bench45 auto_test45; do g++ -O3 -march=x86-64-v3 -std=c++17 -fopenmp "$f.cpp" -lgmpxx -lgmp -o "$f"; done
export OMP_DYNAMIC=FALSE
./regression45
./test45 > test45.log
python verify45.py
for s in 4502 4503 4504; do ./bench45 $s > bench$s.csv 2> bench$s.log; done
python select45.py
# Rebuild auto_test45 after regenerating profiles45.hpp
g++ -O3 -march=x86-64-v3 -std=c++17 -fopenmp auto_test45.cpp -lgmpxx -lgmp -o auto_test45
./auto_test45
g++ -O1 -g -march=x86-64-v3 -std=c++17 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie test45.cpp -lgmpxx -lgmp -o test45_san
ASAN_OPTIONS=detect_leaks=1 ./test45_san > sanitizer45.log
cmp test45.log sanitizer45.log
```

## Results and limitations
AMD EPYC 9V74, 4-core cgroup quota, 5 visible CPUs. Benchmark: 3 seeds, 3 input profiles (integer starting state, small rational denominator 7, wide rational denominator 2^129), 3 counts (64,512,4096), 3 update types (all state values changed, damping changed, no changes), 2 representations x 1–4 threads. 216 candidate rows per seed; 5 randomized-order timings each; run plus output export timed, cache reset outside timing, no graph construction, no input generation. 648 rows, 3240 timings. Compare against fastest measured GMP thread count in each seed. Training seed picks a single compact thread count per profile/count maximizing worst ratio over both changed workloads. Both held-out seeds and training must achieve >=1.05x. Six of nine profile/count pairs accepted, best minimum across active workloads and seeds 1.65552x (integer,512,2 threads). Same compact representation parallel vs serial max minimum across seeds 1.94602x (individual scenario, not selection guarantee). No-change measured but excluded from acceptance. Wide profile not accepted. No universal speed or optimality guarantee. PhysicsPlan is explicit host-profile opt-in, caller chooses profile; does not enforce data distribution or adapt online. Unknown/unmeasured shapes default to serial GMP; this is safe but not necessarily fastest. Selection test validates correctness, not additional performance. Inline buffer bytes are not RSS. No GPU/nvcc/nvidia-smi available locally. Inherited CUDA files unchanged, uncompiled in this turn. No energy, TSan or RSS measurement. Geometry parallel correctness tested, separate performance not measured. No arbitrary-width new sweep in this turn.

Correctness: inherited mixed graph 288 frames, 89,862 comparisons, 48 rollback checks; new physics 144 frames, 115,776 comparisons, 48 rollback checks; independent Python Fraction 512 comparisons across 256 widths; benchmark 8,830,080 comparisons; selected API 27 frames, 84,096 comparisons. Total 9,120,326 repeated value checks, zero mismatches after reference correction. First physics reference used noncanonical GMP rational damping values; corrected reference and benchmark edits to canonicalize before arithmetic, reran from scratch. Initial failed run excluded. ASan/UBSan physics test passed; sanitizer rerun not counted again.
