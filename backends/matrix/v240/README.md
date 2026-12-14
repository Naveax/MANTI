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

## Full-history revision
The first targeted source 9b6922c72a38191c39e65c41cfaf85f4fef87e86 has
4/4 hosted jobs and actual ZIP CRC/digest verification. Its 15,456 raw
samples, 3,192 cross-compiler checksums and 47,104 oracle preflight
executions passed. Both Intel runners executed forced AVX2/BW/VNNI.
This is targeted evidence, not a general speed acceptance.

The new full_matrix.hpp retains V239's flat variant, inserts the proven
hybrid after periodic/prefix/entry admission and retains all old engines.
fast_panel.hpp is a separate bounded-index rejection experiment, not the
historical candidate: collisions can cause safe false negatives, and
local timing did not justify replacement. All versions are actual measured
controls. The complete historical workload is extended to 62 warm routes,
49 preparation-inclusive batch routes, six structured routes, and three
tiny routes, retaining V239 as a control. The original historical seeds
and external engines are unchanged. Full hosted evidence is pending.
Local full-wrapper: 76 outputs, 26 denials, 56-profile three-route compare
with 10,752 preflight comparisons and 3,528 measured rows. Selected local
medians vs V239 3.8594x warm, 2.4242x batch1, 3.1031x batch4, 3.4510x
batch16, 3.0951x batch64. Individual regressions remain. General FAIL;
production NO-GO. No default dispatcher or physical GPU changes.
