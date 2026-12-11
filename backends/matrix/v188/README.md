# V188 — bounded-evidence runtime dispatcher

Experimental **non-oracle** one-shot exact matrix dispatch. This is not MANTI's default.

At runtime, 4 fixed pairs of A rows and 4 fixed pairs of B columns are tested using up to 4 sampled elements per pair (at most **32 comparisons / 64 input-element reads**). If at least two sampled equalities appear on either axis, dispatch selects V178's existing exact adaptive axis engine; otherwise it performs an exactly validated dense V176 execution. Small products (<=32768) take the dense route without sampling.

Sample equality is **never** an identity or elimination proof: it can only select a route. The exact engine verifies the actual identity before any elimination. All original inputs are range validated, regardless of sampled candidates. External output ownership and error-state atomicity are preserved; no timing-driven oracle or per-call benchmark is used.

Benchmark is same-run randomized order: 14 routes, including V188 dispatcher, V166, V173 SIMD, V176, V178, V179, V180, V183, V184, V186, Eigen, FLINT, OpenBLAS and direct exact dense. It uses 4 sizes × 12 input profiles × 9 repetitions = **6,048 samples/compiler**. Profiles 0–3 are development/training, 4–7 validation and 8–11 held-out evaluation fixtures (public and fixed, not truly secret unseen data). Non-finite, missing, duplicate or zero timings are invalid.

Acceptance requires exact GMP + sanitizer PASS and separately evaluated end-to-end performance against the fastest eligible same-run control. A route-specific win is not an overall speed victory. No change to SÜTLAÇ or existing/default engines.
