# UACG V31 — compact indexed DAG and level-parallel execution

CPU research prototype, single writer. V30 archive verified 13/13 manifest entries. V31 uses immutable CSR parent offsets, packed parent IDs (every integer width 0..32), level order, and OpenMP with a serial fallback for narrow graphs. Parent list order and original FP32/FP64 arithmetic order are retained; FMA contraction disabled. All updates stage world output and validate before swapping; numeric failures restore local state. No global rounding/environment guarantees outside tested default FP modes.

## Adaptive policies
Every feasible parent-index width from the actual maximum parent ID's bit_length() through 32, 1..4 requested threads and full/dirty scan were measured on 8195 nodes. A fixed minimum level-width cutoff of 256 avoids OpenMP for narrow graphs. Zero bits is a constant ID 0 or empty parent list, not zero memory for the full graph. A padding word is included. No claim of arbitrary-width arithmetic; this is graph index storage, not matrix precision. No sparse event queue in the compact engine. The adaptive wrapper retains V30 for unvalidated profiles and converts to V30 atomically on parent-list edits; it does not auto-switch each frame or optimize conversion cost. Profile class and expected patch density are caller supplied. `compact_indices` policy minimizes parent payload, not total memory. Python parent tuples in the wrapper, CSR offsets, level/order arrays, matrices, staged world buffers, undo, and process RSS are excluded from parent payload comparisons. Native C ABI requires validated arrays; not hardened against arbitrary pointers. The compact backend is not a replacement for all prior geometry modules.

## Reproduction
Linux x86-64, C++17, OpenMP, NumPy.
```
unzip -o uacg_v30_research.zip -d v30
(cd v30 && g++ -O3 -march=x86-64-v3 -ffp-contract=off -std=c++17 -shared -fPIC dag30.cpp -o libdag30.so)
g++ -O3 -march=x86-64-v3 -ffp-contract=off -std=c++17 -fopenmp -shared -fPIC dag31.cpp -o libdag31.so
OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 python test31.py
OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 python bench31.py
OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 python integration31.py
```

## Evidence
Intel Xeon Platinum 8573C virtual CPU, cgroup CPU quota four. 149358 codec values, 1580112 matrix scalar checks, 720 update cases, 128 invalid input/overflow rollback cases. The benchmark compares V31 public update vs V30 public sparse/scan/full/auto, with input patches and output snapshots outside timing; Python validation is included and differs between engines. 3616 candidates, 13408 timed samples, 387066240 scalar output comparisons (once per measured configuration, not per timing repetition). Candidate order shuffled within training; V30 measured in fixed mode order and held-out timing performed sequentially; not randomized paired cross-engine measurement. Three training repetitions, nine holdout repetitions, median. Two held-out seeds (311,312), training seed 310. 14/20 profiles exceed 1.05x against fastest V30 measured mode in both holdouts; 10/10 full patch and 4/10 small patch. 3.554x best conservative speedup (minimum of two holdouts); peak individual median ratio 3.579x. Same-width serial V31 separately measured; parallelism alone is not the source of all V30 gains. Narrow chain candidates with requested >1 threads run serial due to cutoff. Integration: 100 updates, 20 parent edits, 20 invalid edits, 13767636 scalar comparisons; 14 compact/6 mutable selections. Total 402413988 matrix scalar comparisons + 149358 codec comparisons, zero mismatch, repeated values included. Initial benchmark failed on numpy.int64.bit_length; corrected and full sweep rerun. No GPU, energy or peak RSS measurement. No general optimum claim; profiles specific to this CPU and synthetic workloads. Physical GPU acceptance remains untested.
