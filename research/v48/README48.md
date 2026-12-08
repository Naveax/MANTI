# UACG V48 — exact batch incremental spatial update

V47 archive manifest 20/20 verified, CRC valid. This delta adds batch48.hpp, which uses the same Contact API and removes each old unordered incident pair once, changes cell membership and positions, then adds each new unordered incident pair once. Pairs with two moving endpoints are assigned to the lower ID. Unchanged positions do not activate a particle. Exact rational force sum, no intermediate frame physics. Wide coordinate fallback and input validation retained; internal exceptions invalidate state rather than rolling back. Single-threaded, fixed radius/stiffness, independent API not integrated into V46 DAG. O(n) transient active flags; no explicit pair cache. No continuous collision detection.

Benchmark AMD EPYC 9V74, four CPU cgroup quota, single-threaded. Same generated frames for all methods. 4 scenes, 256/1024 particles, 1/8/n/4/n edits, 3 consecutive frames, seeds 4802/4803/4804, 10 configurations per profile: V46 full SweepX/Y/Z/Grid1, V47 factors 1/2/4, V48 factors 1/2/4. 960 rows, 2880 frame timings, 5529600 force coordinate comparisons. Training seed 4802 selects batch factor; compare against fastest observed V46/V47 per seed; require >=1.05 each. 3/32 accepted, maximum 1.078137x; against best V47 alone max 1.7922x but that profile loses to full V46. Setup excluded, update input copying and output copying included. inline_bytes excludes heap and transient active flags; no RSS/energy. Candidate counts include old and new checks. Selection is explicit opt-in, not automatic migration. Threshold and candidate factors chosen for this experiment.

Regressions: 576 frames, 222912 comparisons, 1152 rejects. Independent Python Fraction: 128 frames, 6528 comparisons. Edge tests: 1152 coordinates, 8 exact half candidate counts, 8 invalid denominator rejects. Total 5760192 comparisons (including repeated values, excluding sanitizer repeats). ASan/UBSan pass on main regression. GPU, TSan, energy, RSS not tested.

Reproduce in this directory (GMP development headers required):
```
g++ -O3 -std=c++17 test48.cpp -lgmpxx -lgmp -o test48 && ./test48
g++ -O3 -std=c++17 oracle48.cpp -lgmpxx -lgmp -o oracle48 && python3 verify48.py
g++ -O3 -std=c++17 edge48.cpp -lgmpxx -lgmp -o edge48 && ./edge48
g++ -O3 -std=c++17 bench48.cpp -lgmpxx -lgmp -o bench48
for s in 4802 4803 4804; do ./bench48 $s > bench$s.csv; done
python3 select48.py
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer test48.cpp -lgmpxx -lgmp -o test48san && ./test48san
```
