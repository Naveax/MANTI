# V187 — immutable prepared-left exact cache

Experimental, **not** the default MANTI engine. This branch introduces caller-owned immutable preparation of A for repeated `A × B_i` calls.

- All original A elements are validated once before copying; no caller pointers are retained.
- Repeated A rows are accepted only after exact elementwise equality. Hashes are **filters**, not proofs. Exhausted collision budgets fall back safely to identity.
- The prepared object stores a compact copy of exact unique rows when it saves at least 12.5% of row storage. Otherwise it stores a full owned snapshot.
- Each B is still validated in full, including zero-contribution values. Output uses the existing exact 64-bit engine with safe ISA fallback.
- The returned result is independently allocated. Concurrent read-only calls are allowed; no mutable shared workspace.
- Exceptions leave caller stats unchanged. The prepared object remains usable after an invalid B.

Benchmark routes: V186 adaptive/forced, V184, V185, V176 adaptive/forced, V177, V178, V179 adaptive/forced, V180 forced, V183, V166 AVX2 outer, V173 four-row SIMD, Eigen, FLINT, OpenBLAS, prepared warm and prepared cold (construction plus one call): 19 competing routes total. Profiles are partitioned into non-overlapping **training (0–3)**, **validation (4–7)** and **blind (8–11)** input distributions. No thresholds may be tuned from blind profiles. Raw timings and preparation cost are retained, and the audit computes 1, 8 and 32-call amortized performance against the **fastest valid measured** non-prepared route.

The goal is to determine whether a one-time exact A-row certificate converts mathematical elimination into a real throughput gain. The previous V186 experimental engine is unchanged. No SÜTLAÇ port is performed.
