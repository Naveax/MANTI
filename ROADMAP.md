# MANTI research roadmap

- V51: migrate original sources and measurements with provenance; establish reproducible CPU correctness baseline.
- Integrate V50 with the generic DAG, rational arithmetic and geometry backends; retain exact results and explicit fallback.
- Calibrate SIMD, bit-width, threads and memory jointly; use strong references and independent holdouts. Keep kernel-only and end-to-end timings separate.
- Add Windows portability (LLP64 and compiler support), AVX2/AVX-512 feature dispatch and sanitizer/concurrency checks.
- Compile and validate CUDA on real hardware; compare native and optimized GPU kernels including transfers, VRAM and energy. No GPU performance claim before validation.
- Publish an alpha only after acceptance gates, license review and documented reproducibility.
