# UACG V47 — persistent spatial cells and exact incremental force accumulation

V46 archive: 40/40 SHA-256 entries verified. V47 is an independent stateful contact API (`incremental47.hpp`) with unchanged V46 reference and a measured-factor recommendation (`profiles47.hpp`). It is not yet inserted into the V46 transactional DAG cache.

For each edit, subtract all old pair forces incident to the edited particle; update its cell membership using swap removal; add its new incident forces. Sequential edits are exact, including pairs where both endpoints move (intermediate contributions cancel). Unchanged pairs are retained through the force accumulator rather than an explicit pair list. Cell width is factor * radius, factor >=1; negative positions use floor division. Wide indices trigger full V46 recomputation (SweepX fallback); a later reset can recover grid mode. Duplicate and out-of-range edits and noncanonical rationals with zero denominator are rejected before mutation. Internal exceptions during incremental mutation invalidate the engine, requiring reset; not a full transactional rollback for arbitrary internal failure. Fixed radius and stiffness per instance, no concurrent mutation. No continuous collision detection.

## Benchmark
AMD EPYC 9V74, cgroup quota 4 CPUs. Single-threaded. Four V46 scene distributions, n=256/1024, 1/8/n/4/n edits, 3 consecutive frames per profile, 3 seeds 4702/4703/4704. Compare V46 SweepX/Y/Z and Grid factor 1 against persistent grid factors 1/2/4. All methods consume identical frames. V46 receives prepared full snapshots; V47 receives edits by value and copies the force output. Setup, scene generation, reference check excluded from main update timings. Each CSV row is median of 3 different consecutive frames; candidates summed across those frames. Force coordinates checked against full SweepX. Training choice frozen by seed 4702; minimum speed against fastest measured full candidate per seed >=1.05 required. 20/32 profiles accepted; best 123.6732x for dense 1024, one edit. No claim of speedup vs other incremental spatial algorithms. Whole-scene motion rejected. Recommendation function is explicit opt-in, not a runtime migration engine. Separate setup47.csv measures initial reset and full grid on independently generated scenes; 18 additional comparisons of 3072 coordinates. inline_bytes includes position/force objects, cell key/slot vectors, buckets and cell vector capacity; excludes GMP allocations, hash node overhead, allocator overhead, transient edits/output, RSS.

## Reproduction
```
g++ -O3 -std=c++17 test47.cpp -lgmpxx -lgmp -o test47
./test47
g++ -O3 -std=c++17 bench47.cpp -lgmpxx -lgmp -o bench47
for seed in 4702 4703 4704; do ./bench47 $seed > bench$seed.csv; done
python3 select47.py
g++ -O3 -std=c++17 oracle47.cpp -lgmpxx -lgmp -o oracle47
python3 verify47.py
g++ -O3 -std=c++17 setup47.cpp -lgmpxx -lgmp -o setup47
./setup47 > setup47.csv
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer test47.cpp -lgmpxx -lgmp -o test47san
./test47san
```
Regression 576 frames, 222912 comparisons (positions, forces, conservation), 1152 invalid edit rejections. Python Fraction independent 128 frames, 6528 force coordinates. Main benchmark 672 rows, 2016 timings, 3870720 force comparisons. Setup 55296 additional coordinates. ASan/UBSan passed. Total 4155456 comparisons excluding sanitizer repeats and reference construction. No GPU compiler/device validation, energy, RSS, TSan or parallel pair accumulation. No production acceptance.
