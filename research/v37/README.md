# UACG V37 — block-owned parallel commits and guarded resident affine arithmetic
V36 archive: 33/33 SHA-256 manifest entries verified. New commit37.hpp extends V36 LevelEngine using two phases: read-only evaluation/equality, then one owner per storage block (both packed fields, width changes and dense promotion). No reads concurrent with writes. Changed children are propagated serially after commit. Failure invalidates state; full() restores validity, not transactional rollback. The graph is immutable and must outlive the engine. One external caller. Internal packed store is trusted, not hostile-input serialization. Live36 modifications expose block ID/count only. U36_BORROW used on both candidate and V36 comparator. New scheduler retains scratch capacity, adds block heads/links and flags. No hard RSS cap or automatic migration.

DAG benchmark: 4099 nodes, 128 inputs, 4 profiles, 2 shapes, 3 edit counts. 12 configurations per candidate (3 blocks x 2 quanta x 2 thread counts), 3 V35 references; 648 configurations per seed, 3 independent input/edit seeds. Same topology across seeds. 288 matched new/old configurations; 23 improve >=5% across all three seeds vs matched mode. Against fastest measured V36 mode in each seed, no training-selected profile preserves >=5%; against training-fixed V36 choice 2/24 do, but neither passes stronger criterion. V35 also wins all 24. Keep prior default. Timing excludes initialization, external output copy and check. Scratch accounting is not RSS. All 47,810,736 benchmark outputs checked against GMP full reference. 960 regression frames, 494,400 DAG results, 15,285,855 packed-field comparisons, 1,024 width checks, 2 invalid inputs; duplicate UBSan run passed, excluded from count.

lanes37.hpp: separate unsigned, word-aligned lane format, width 1–64. Exact x*k+y on packed words (scalar C++ loop and explicit AVX2), no lane extraction in kernel. A conservative maximum bound proves no carry can cross lane boundaries. Scalar loop may be auto-vectorized. Unused word bits and last padding are zero for packed inputs. Public C++ struct is trusted after construction, not safe against direct metadata/word mutation. No signed/zigzag/rational operations, independent lane multipliers, arbitrary precision or V36 live DAG integration here. Width zero handled by previous constant engine, not this module. Strong benchmark uses 16,387 values, k=1,3,7, all safe input widths and every valid lane width up to 64, 5,860 distinct (input width,k,lane width) combos across 186 profiles; 3 seeds, 17,580 candidate runs. Fixed candidate selected using training median; independent holdouts check >=1.05x in each. Native baseline smallest standard type able to hold result, compile-time coefficient, -march=x86-64-v3; resident buffers preallocated. Cold benchmark includes allocation, pack, output copy construction, execute, unpack; compare against resident UINT64 native using same uncompressed input/output representation, not cold allocation equivalent. No cold profile accepted. No memory-budget increase in 42 accepted profiles; 10 select wider-than-minimum lane. Maximum 3.546x resident, payload ratio 0.25044, only array payload (not metadata). Runtime integration not implemented; policy37.py produces offline selection records. Initial weaker runtime-coefficient baseline kept separately; not included in final count. 2,880,834,600 repeated strong-benchmark comparisons (seven resident and three cold checks per configuration); each resident comparison checks second kernel, alternating order. Independent UBSan testlanes covers both kernels, alias output, empty/tails, 0/1/3/7/max coefficients, all 1–64 widths, overflow rejection. 8,960 cases, 1,041,920 comparisons, 66 rejections. Final counted value comparisons/checks 2,945,468,535 including DAG field and width checks; no duplicates from UBSan DAG or initial benchmark. Not independent cases. 0 observed mismatch.

## Reproduction (Linux LP64, GCC, GMP, OpenMP, AVX2)
```
g++ -O3 -std=c++17 -fopenmp -DU36_BORROW test37.cpp -lgmpxx -lgmp -o test37
./test37
g++ -O1 -g -std=c++17 -fopenmp -DU36_BORROW -fsanitize=undefined -fno-sanitize-recover=all test37.cpp -lgmpxx -lgmp -o test37_ubsan
./test37_ubsan
g++ -O3 -std=c++17 -fopenmp -DU36_BORROW bench37.cpp -lgmpxx -lgmp -o bench37
OMP_DYNAMIC=false ./bench37 37001 > train.csv
OMP_DYNAMIC=false ./bench37 37002 > holdout.csv
OMP_DYNAMIC=false ./bench37 37003 > holdout2.csv
g++ -O3 -std=c++17 -march=x86-64-v3 lanebench.cpp -o lanebench
./lanebench 37111 > strong_train.csv
./lanebench 37112 > strong_holdout.csv
./lanebench 37113 > strong_holdout2.csv
g++ -O2 -std=c++17 -march=x86-64-v3 -fsanitize=undefined -fno-sanitize-recover=all testlanes.cpp -o testlanes
./testlanes
python3 policy37.py
```
Current CPU AMD EPYC 9V74, 4 CPU quota. No GPU, energy, ASan, TSan, RSS or Windows validation. No main experiment count changes; research prototype. Width performance above 64 and direct rational lane arithmetic remain open. No universal optimum guarantee.
