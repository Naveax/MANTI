# V241 cached exact preparation research

Targeted, stacked research only. Based on V240 full-history source
aac752d74ff6f18ac1a98237d78e986cd60bba91. No edits to V240 or earlier
engines and no default dispatcher activation. Retarget after parent
research acceptance; no merge on targeted evidence alone.

Cached candidate: a preparation-local bucket of previously proved original
B rows. Sampled coordinates are rejection-only. Complete byte equality
against an already range-validated signed64 row proves both the original
value range and grouping. Duplicate rows do not change anchor gcd.
No reference to caller B survives construction.

Factor candidate: cache proof plus once-only exact base normalization
after proving every weight in {-3,-2,-1,1,2,3}. Each representative has
signed coefficient anchor/gcd; division by 1,2,3 is specialized and the
remainder is checked. All original signed20 A coordinates validated before
mutation, exact signed64 result, existing SIMD arithmetic bounds retained.
Distinct actual receipt ranges 125..130 and 131..136.

Local AMD Ryzen 5 2600X: 48 fixtures (including k=512), four actual engines,
4032 raw measurements and 12288 oracle preflight comparisons. Factor vs
V240 medians: warm 1.0047x, batch1 1.1924x (44/48 wins), batch4 1.0717x
(43/48), batch16 1.0137x, batch64 1.0052x. Paired preparation median saved
10500 ns batch1 and 13050 ns batch4. Strongest same-run batch1 median
1.0808x. Individual losses remain. Two held-out wrapper comparisons add
7056 raw measurements and 21504 oracle preflight comparisons. Separate
collision tests: 48 output and 48 denial checks (local AVX2); ASan/UBSan
collision and factor tests pass. Hosted ISA and independent evidence pending.
General historical performance FAIL; production NO-GO; physical GPU NOT_RUN.
