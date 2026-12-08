# UACG V35 research prototype

V34 archive verified against its 28-entry SHA-256 manifest. V35 adds an incremental, level-bucket scheduler (Frontier<Rat>) and bit-packed fields for small signed rationals. Frontier preserves exact rational operations and skips propagation when canonical values are unchanged. Each dirty level can be computed with OpenMP; propagation remains serial. Graph must remain immutable and outlive the engine; only one caller may mutate an engine. Invalid edits are rejected before mutation; arithmetic failure invalidates state, requiring full() to recover (not atomic rollback). Thread options 1–4 and cutoffs 16/64/256 were benchmarked against V34 Rat heap update, not against every V34/GMP/full mode. 48 synthetic profiles, 11 candidates each, 3 runs with different input values and edits; graph topology generator seed is fixed across runs. Timing excludes construction, reference checking, output copies and edits construction. 5 timed repetitions, 1 warmup per candidate. 40/48 profiles pass >=5% across train and both holdouts. Max conservative gain 3.877x vs heap, 1.941x from parallelism vs same Frontier single thread. Profiles are for the tested sizes/shapes, caller chooses explicit profile; no live switching between stateful engines. Integration correctness tested with fresh seed, not performance.

Field supports widths 0..64, including 0 for all-zero field. SmallBlock stores signed numerator using ZigZag and denominator minus one in independent bit fields; supports V34 small range, not large GMP values. Pair values preserved verbatim; canonicalization remains caller responsibility. Internal representation only; no hostile-file parser or stable serialization. This codec is not yet used for live DAG result storage. Exhaustive triangular width sweep: 2145 candidates per seed, two seeds, 4099 same values per minimum width, 7 timing repeats; read-and-sum timing excludes packing and metadata. 37/65 minimum widths have a wider candidate with >=5% speedup on both runs when cap=64. Per-budget policy permits only tested widths within caller cap, defaults to minimum; 324/2145 budget combinations improve in both runs. This is not a global optimum or SIMD comparison. Payload sizes are word rounded and exclude metadata.

## Build/reproduce (Linux x86_64 LP64, GCC, GMP, OpenMP)
```
g++ -O3 -std=c++17 -fopenmp regression.cpp -lgmpxx -lgmp -o regression
./regression
g++ -O3 -std=c++17 -fopenmp bench35.cpp -lgmpxx -lgmp -o bench35
./bench35 35002 > train.csv
./bench35 35003 > holdout.csv
./bench35 35004 > holdout2.csv
g++ -O3 -std=c++17 bitbench.cpp -o bitbench
./bitbench 35002 > bits_train.csv
./bitbench 35003 > bits_holdout.csv
python3 policy.py
g++ -O3 -std=c++17 -fopenmp integration.cpp -lgmpxx -lgmp -o integration
./integration
g++ -O1 -g -std=c++17 -fopenmp -fsanitize=undefined -fno-sanitize-recover=all regression.cpp -lgmpxx -lgmp -o regression_ubsan
./regression_ubsan
```
CPU: Intel Xeon Platinum 8573C, cgroup CPU quota 4. GPU, power, RSS, ASan/TSan not measured this release. 97,345,505 repeated value comparisons (see raw JSON/CSV for actual counts; UBSan repeats separate). No physical GPU acceptance or new main experiment acceptance claimed. Prior V34 sources used unchanged. This is a research prototype, not production-ready.
