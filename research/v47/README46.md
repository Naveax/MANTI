# UACG V46: exact finite-range 3D pair forces

V45 archive verified: 42 manifest entries. V46 adds `contacts46.hpp`, `graph46.hpp`, `auto46.hpp` and tests. Prior source is preserved in the nested V45 archive.

## Semantics
Positions are rational XYZ triples, radius R>0 and stiffness k>=0. For each unordered pair with squared separation s<R^2, accumulate F_i=k(R^2-s)(p_i-p_j), F_j=-F_i. At s=R^2 the pair is excluded; coincident points have zero force. This is a polynomial finite-range repulsion model, not a rigid-body contact solver, continuous collision detector or time integrator. Total internal force is exactly zero. No rounding or square root. All input rationals canonicalized. Grid uses floor(p/(factor*R)), checks 27 neighboring cells and j>i; if cell indices cannot fit safely in signed long it falls back to SweepX. Sorted sweep tests each pair with axis separation strictly less than R. Both are complete because Euclidean distance < R implies each absolute coordinate separation < R. Grid may degrade quadratically in dense scenes. Pair accumulation serial.

`u46::Graph` preserves transactional run semantics and existing V45 nodes. Contact takes positions, [radius, stiffness], outputs force vector. `Node.contact_mode` sets algorithm; `depth` sets grid factor for Contact. Default SweepX. `contact_node` supports explicit measured profile opt-in (not automatic classification). Profiles: 0 sparse cube, 1 dense cube, 2 long thin X scene, 3 four separated clusters. n=256 or 1024, radius=2, stiffness=3/5; exact rational eighth-unit positions. Grid width factors 1..8 tested; not exhaustive real-valued cell widths. Train 4602; holdouts 4603/4604. Training best grid accepted if minimum ratio vs fastest brute/sweep of each data set >=1.05. Otherwise training-best brute/sweep. 5/8 grid profiles accepted. Not a guarantee on other hardware/scenes. Selector correctness tested on seed 4610, not performance. Benchmark includes input copying/canonicalization, broad/narrow phase, force output, sorted contact pair list; excludes graph wrapper, scene generation and correctness checking. Benchmark same pair evaluation for all algorithms; independent Python Fraction reference on 32 small scenes. No comparisons to industrial collision engines.

## Reproduction (Linux GCC, GMP, OpenMP)
```
g++ -O3 -std=c++17 -mavx2 -fopenmp test46.cpp -lgmpxx -lgmp -o test46
./test46 > test46.log
python3 verify46.py
g++ -O3 -std=c++17 bench46.cpp -lgmpxx -lgmp -o bench46
for seed in 4602 4603 4604; do ./bench46 $seed > bench$seed.csv; done
python3 select46.py
g++ -O3 -std=c++17 -mavx2 -fopenmp auto_test46.cpp -lgmpxx -lgmp -o auto_test46
./auto_test46
g++ -O1 -g -std=c++17 -mavx2 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer test46.cpp -lgmpxx -lgmp -o test46san
./test46san > sanitizer46.log
```
CPU AMD EPYC 9V74, cgroup four CPU quota. 288 benchmark rows, 864 timings, 3,558,384 force coordinate and pair comparisons (repeated results included). Regression 170,936 comparisons, 60 frames, 20 rollbacks, 96 wide-grid fallback invocations. Python 672 coordinates, selector 30,720 coordinates. Total 3,760,712 comparisons, excluding sanitizer repeats. ASan/UBSan passed. CUDA compiler absent; no GPU, RSS, energy or TSan measurement. Contact does not yet parallelize pair accumulation. No live dynamic cell maintenance, grid rebuilt when position changes. No production acceptance.

Legacy geometry/integer DAG regression rerun against Graph46: frames=288 comparisons=89862 rollback=48 fanout=PASS
These additional comparisons are separate from the contact total.
