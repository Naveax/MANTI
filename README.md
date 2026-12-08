# MANTI

**Mathematical Adaptive Numerical Transformation Infrastructure**

Less computation. More performance.

Experimental exact arithmetic, adaptive bit-width representation, incremental execution, geometry and physics research. Formerly UACG. The migration keeps legacy identifiers to make historical experiments reproducible.

## Current baseline

V50 persistent exact lattice and rational fallback, derived from V46–V50. The public facade is `include/manti/manti.hpp`. This is a research prototype, not a production or alpha release. The current verified build is LP64 Linux, GCC, GMP and OpenMP; Windows and CUDA are not validated.

```sh
sudo apt-get install g++ cmake libgmp-dev python3
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMANTI_BUILD_BENCHMARKS=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

`docs/V50.md` records the original benchmark methodology and limitations. Reported peak improvements are workload-specific and not additive: V50's equivalent rational-in/out maximum was 1.36x against V49; the distinct native-in/out contract reached 4.48x. GPU, energy and full-process memory have not been validated.

## Layout

- `include/manti/`: current native and rational contact APIs.
- `tests/`: regression, boundary/fallback and independent Python Fraction oracle.
- `benchmarks/`: reproducible CPU research benchmark and profile selector.
- `research/`: historical source and per-version evidence archives.
- `backends/cuda/experimental/`: unvalidated historical CUDA research.
- `docs/`: research notes, inventory and roadmap.

The original sources retain legacy namespaces. The first migration does not claim full DAG/geometry/physics unification. See `ROADMAP.md`.

## Historical migration

44 recovered versions and 1,051 legacy files are preserved. V1–V5 and V13 are unavailable. See [migration record](docs/MIGRATION.md) and [research index](research/README.md). Restore a historical workspace with `python3 tools/restore_evidence.py --version 50`.

## License

No open-source license has yet been selected by the maintainer. GMP and other dependencies retain their own licenses. Publication is not a license grant.

## Optional exact SIMD paths

V53 retains scalar (default), AVX2 and AVX-512F. Set `Config.use_avx2` and/or `Config.use_avx512` explicitly. Unsupported ISA paths fall back safely. See [V53](docs/V53.md). No universal speedup or full Windows support is claimed.

V54 adds opt-in `Config.use_soa` for exact SIMD gathers from an additional persistent axis mirror. Original AoS remains the default; see [V54](docs/V54.md).

V55 adds optional per-axis signed 8/16/32/64-bit coordinate mirrors (`Config.use_compact`), lossless promotion and exact SIMD staging. See [V55](docs/V55.md). The existing AoS remains authoritative.

V56 adds optional sparse worker force accumulation (`Config.use_sparse_force`); dense worker buffers remain default. See [V56](docs/V56.md).

V57 provides explicit measured calibration via `manti/calibrate_contact.hpp`; holdout and amortization gates preserve the caller baseline when the candidate is not justified. See [V57](docs/V57.md).
