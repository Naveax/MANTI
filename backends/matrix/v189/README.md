# V189 — Immutable PreparedRight and caller-owned Workspace

Experimental exact-integer repeated-multiplication engine. **Not the default dispatcher.**

When B is retained between calls, construction validates every input element, creates an immutable owned snapshot, and identifies identical B columns by exhaustive equality checks after bounded hash candidate filtering. It stores only proven representatives if at least 1/8 of columns can be eliminated; otherwise it keeps the complete B. Runtime input A is validated on **every** call, including discarded/zero contributions.

Two distinct output modes:
- `multiply(A, stats, allow_avx2)` delegates to the existing exact validated V176 SIMD/scalar kernel for compact B, returns independent newly owned output.
- `multiply_into(A, workspace, stats)` executes a checked-range scalar row-major kernel into a caller-owned reusable workspace. After the first allocation for a given shape, the workspace needs no new output/compact allocation. One workspace per concurrent call. A must not alias either workspace vector.

All integer products fit signed64 (each term <= 2^40, at most 512 accumulated terms <= 2^49); there is no modulo arithmetic, floating-point approximation or speculative axis elimination. Hash collisions cannot change results. Preparation snapshots B, so changing or freeing the original input never changes the result. Invalid A leaves Stats and Workspace untouched; allocation failure leaves Stats untouched but does **not** promise a transactional Workspace.

Verification: 1,152 distinct GMP-exact shape/magnitude/structure cases per job; AVX2 allowed/disabled, forced hash collision, workspace parity and reuse, invalid shape/range, immutable B and aliased output rejection. Normal GCC/Clang and ASan/UBSan both run.

Performance: one fixed B, independently changing A each repetition. Compare exact warm and cold timings in the **same randomized benchmark** against V176, V184, V186, V188, Eigen, FLINT and OpenBLAS. 4 sizes x 9 profiles x 9 repetitions x 9 routes = **2,916 timings/compiler**; train/validation/public held-out groups are split. Preparation cost is measured, not hidden. Break-even uses prep_ns/(strongest control time - prepared warm time), and is undefined if there is no warm advantage. Each route has independent exact parity.

No existing/default engine or SÜTLAÇ files are changed. Mathematical acceptance and overall performance acceptance are independent.
