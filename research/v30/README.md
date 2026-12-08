# UACG V30 — transactional parent edits and bounded sparse traversal

Research CPU prototype; single writer. V29 archive verified 13/13 SHA-256 records before use. Ordered affine multiplication retains the original FP32/FP64 operation sequence, with FMA contraction disabled. The native interface assumes validated arrays from its Python wrapper. Not a hardened untrusted-input C API.

## Changes
- Mutable parent and child adjacency lists enable single-node parent-list edits when the existing topological order remains valid. Parent order is semantically significant. Affected world matrices propagate only when their bit patterns change.
- Edits preallocate adjacency replacements, then swap and recompute with an undo log. Invalid world values restore graph, local and world state. An edge that violates the existing rank uses V29-style atomic rebuild and cycle validation instead; node addition/removal still rebuilds.
- Budget mode starts a topologically ordered heap; on reaching a measured evaluated-node budget it switches to a scan of the remaining topological suffix, without recomputing already evaluated nodes. Sparse, scan and full remain available.
- Selector accepts only profiles achieving >=1.05x relative to V29 auto in both held-out datasets. Other profiles use V29-style sparse/scan on V30, NOT a guarantee of V29 performance. The caller supplies graph class; the profile is specific to 8195 nodes and this machine. Recalibrate after changes to workload or hardware. Default auto uses conservative sparse/scan; explicit budget remains available.

## Reproduce
Linux x86-64, C++17, Python 3, NumPy. Build with the same settings as measurements:
```
unzip -o uacg_v29_research.zip -d v29
g++ -O3 -march=x86-64-v3 -ffp-contract=off -std=c++17 -shared -fPIC dag30.cpp -o libdag30.so
(cd v29 && g++ -O3 -march=x86-64-v3 -ffp-contract=off -std=c++17 -shared -fPIC dag.cpp -o libdag.so)
OPENBLAS_NUM_THREADS=1 python test30.py
OPENBLAS_NUM_THREADS=1 python bench30.py
OPENBLAS_NUM_THREADS=1 python integration30.py
```

## Evidence
- test30: 3,752,832 scalar comparisons, 770 data updates, 386 topology edits (310 incremental, 76 rebuild), 124 invalid input rejection tests. NumPy reference with ordered affine operations, including random nonidentity coefficients, cycle and numeric failure rollback.
- bench30: 126 workload rows, 5,040 data-update timing samples, 180 topology edit comparisons (all rank-preserving), 451,380,600 scalar comparisons. 8195 nodes, 3 graph kinds, FP32 and FP64, 3 seeds, 7 patch sizes, 8 candidate engines; timings are medians of five shuffled samples. Topology edit baseline is the V29 public full rebuild API; list edits are prepared before timing. Input patch preparation and snapshots are outside timing. Topology speedup does not imply equivalent arithmetic or full pipeline speedup. The two held-out seeds show 16.37–211.60x topology gains across the reported per-case medians. For data updates only FP32 chain profile passed both >=5% tests (1.1148x, 1.1123x). 35 policies per profile were scored, not exhaustive budgets.
- integration30: 72 updates, 3,595,968 scalar comparisons; selected profile and fallback paths match V29 full. No timing claim for this integration test.
- Total 458,729,400 compared scalar results, zero mismatches; repeated values included.

## Limits
Intel Xeon Platinum 8573C virtual CPU, cgroup quota four CPUs, single-threaded native arithmetic. No CUDA device/compiler available; no GPU or energy validation. No full geometry integration in this iteration. Mutable vector adjacency coexists with original CSR buffers, adding memory; peak RSS not measured. No parallel DAG execution, online self-tuning, or new arbitrary-width arithmetic in this release. Sparse heap work budget is a node count, not a wall-clock bound. Other graph profiles can regress against V29. Keep V29 when ordinary update speed is the main constraint. No universal optimum claimed.
