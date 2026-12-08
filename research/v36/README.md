# UACG V36 — live packed rational DAG (research prototype)
V35 delta archive 21/21 manifest entries verified. Prior rational34.hpp modified only to grant internal trusted Access friendship. Live block storage holds ZigZag numerator and denominator-minus-one fields separately; each field grows to the necessary width or configured quantum, 0 means all zeros. On first wide value a block converts to dense Rat storage; explicit compact() can repack it after all values become small. Full initialization uses a temporary dense array. No fixed GMP integer width limit beyond available resources. No hostile-input format; internal Field/Block/Store methods assume validated indices and canonical values. Graph must be immutable and outlive engine. Single external caller. Failed arithmetic invalidates engine until full() recovery (not rollback); invalid edits rejected before mutation. Parallel level engine reads stable storage concurrently, then commits serially to avoid shared-word write races. Wide read borrowing is opt-in compile-time U36_BORROW; borrowed references never outlive evaluation; parallel phase has no writes. It does not remove all GMP temporaries or result copies.

## Benchmarks
4099 nodes, 128 inputs, 4 value profiles, 2 graph shapes, 3 edit counts (24 profiles). Original graph generator uses same topology seed across runs; independent random input and edit seeds 36002/3/4. Heap packed search 5 block sizes (16/31/64/127/256) x 4 bit quanta (1/4/8/16); level packed search 3 blocks (64/127/256) x 2 quanta (1/8) x 3 thread counts (1/2/4), cutoff 64. Each run includes V35 Frontier<Rat> 1/2/4 thread cutoff 64 reference. 20+18 packed candidates per profile, 912 packed configurations total, 3168 candidate measurements including repeated references across 3 seeds, each 5 timed updates and 1 warmup. All output values verified against independent GMP Engine<Q> full reference each repetition. Timings exclude graph construction, input edit creation, validation comparisons, full output export and initialization (init_ns recorded separately). Byte accounting includes capacity of packed vectors, dense Rat arrays, block metadata, and peak parallel Rat scratch object array as a conservative sum of maxima. Excludes GMP limb allocations, allocator overhead, graph, scheduler, full initialization temporary, stack, and process RSS. V35 comparator 16*n Rat array only. No hard memory-cap enforcement: later input growth can change storage. Policy selects from training data only, fixed choice checked against two holdouts, with user-adjustable example caps; rejected choices remain unapproved. Baseline is fastest measured V35 in each run; no packed speed profile accepted. Default recommendation remains V35. No automatic state migration. 7/24 profiles accepted under 75% of reference result-array bytes and <=3x slowdown, 11/24 at 50% and <=5x, 3/24 at 25% and <=10x. Best accepted memory ratio 4.7088x incl block metadata and peak scratch, 3.56x worst measured slowdown for this case.

Wide-copy experiment: six profiles, 18 packed modes, 3 independent seeds 36012/13/14, same benchmark with p=3 only. 96/108 matched modes gain >=5% in all three runs with borrowing, best conservative 1.8147x against copy variant, not V35. Fastest training borrow candidate still slower than V35 in all six profiles. No claim of universal optimum. This variant is not included in the earlier narrow-data memory policy.

## Reproduce (Linux LP64 GCC, GMP, OpenMP)
```
g++ -O3 -std=c++17 -fopenmp test36.cpp -lgmpxx -lgmp -o test36
./test36
g++ -O3 -std=c++17 -fopenmp testlevel.cpp -lgmpxx -lgmp -o testlevel
./testlevel
g++ -O3 -std=c++17 -fopenmp -DU36_BORROW testlevel.cpp -lgmpxx -lgmp -o testborrow
./testborrow
g++ -O3 -std=c++17 -fopenmp bench36.cpp -lgmpxx -lgmp -o bench36
g++ -O3 -std=c++17 -fopenmp benchlevel.cpp -lgmpxx -lgmp -o benchlevel
for pair in '36002 train' '36003 holdout' '36004 holdout2'; do set -- $pair; ./bench36 "$1" > "$2.csv"; ./benchlevel "$1" > "level_$2.csv"; done
python3 policy36.py
g++ -O3 -std=c++17 -fopenmp benchwide.cpp -lgmpxx -lgmp -o widecopy
g++ -O3 -std=c++17 -fopenmp -DU36_BORROW benchwide.cpp -lgmpxx -lgmp -o wideborrow
for s in 36012 36013 36014; do ./widecopy $s > copy_$s.csv; ./wideborrow $s > borrow_$s.csv; done
g++ -O1 -g -std=c++17 -fopenmp -fsanitize=undefined -fno-sanitize-recover=all testlevel.cpp -lgmpxx -lgmp -o test_ubsan
./test_ubsan
g++ -O1 -g -std=c++17 -fopenmp -DU36_BORROW -fsanitize=undefined -fno-sanitize-recover=all testlevel.cpp -lgmpxx -lgmp -o borrow_ubsan
./borrow_ubsan
```
CPU Intel Xeon Platinum 8573C, quota 4. No GPU, energy, RSS, TSan, ASan this release. Research prototype, not production-ready. No new main experiment acceptance claimed. Bit arithmetic still unpacks local values; SIMD direct arithmetic not implemented here. Width performance search above 64 bits not completed. Repeated comparisons are not independent cases.
