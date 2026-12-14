# V240 exact proportional row reduction
Targeted research draft. No production/default dispatcher changes. Three
experimental signed64 engines: weighted, segmented, hybrid. The hybrid
wrapper delegates unadmitted inputs to actual V239. Narrow B [-127,127],
at most 16 groups, weights -3..3 excluding zero. Full row cross products
prove proportionality; gcd-based base division is checked. Full signed20
A validation precedes mutation. Group sum <= 3*512*2^20; signed32 SIMD
partial sum <=16*32768*127. Distinct ISA receipts 101..118.
Local AMD Ryzen 5 2600X hybrid warm median 1.959756x (32/32 wins) against
actual V239; batch1 1.443629x (22/32), batch4 1.552091x, batch16 1.661767x,
batch64 1.674165x. Median payload 2252 vs 10799 bytes. Randomized wrapper
held-out profiles: 8 selected / 48 fallback. Hybrid and wrapper ASan/UBSan
pass. Individual batch/fallback regressions remain. Hosted AVX512/VNNI
pending. Full historical same-run V240 controls are required before merge;
the existing historical sources remain untouched. General performance FAIL;
production NO-GO; physical GPU NOT_RUN. Targeted CI alone cannot authorize
merge.
