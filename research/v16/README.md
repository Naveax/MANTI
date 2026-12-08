# UACG V16 — Adaptive exact integer width research

Preserves V15 archive. CPU research prototype; no GPU, no joule measurement, no renderer integration. Tested AMD EPYC 9V74 virtual environment, GCC C++17 and NumPy. Build on x86-64-v3/AVX2 Linux:

```
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC runtime.cpp -o libruntime.so
python verify.py
python bench.py
python profile.py
python test_runtime.py
```

`exact.py`: conservative nonnegative integer ranges for add/sub/mul/div/mod/bitwise operators; unsigned subtraction rejects possible underflow, division rejects possible zero. Range-offset codec has 0-bit known constants, exact payload and canonical padding, with externally supplied count and interval (metadata not free). Python arbitrary precision fallback has no chosen fixed width cap, limited by memory/time; codec verified for every width 0..128 and selected larger widths through 131072. Not an untrusted file decoder: enforce resource limits externally.

`runtime.cpp`: exact unsigned pipeline v=(v XOR c)+b, repeated 1 or 8 rounds in benchmarks. All inputs <=2^B-1; XOR only changes low B bits, each round increases upper block count by at most one, so v < (rounds+1)*2^B. Safe lane width computed before execution. Native reference uses smallest fitting standard input/output types, compiled fixed-round loop. Packed uses independent lanes in 64-bit words, no inter-lane carries if proof holds. Native ABI assumes valid buffers. `runtime.py` validates inputs before narrowing, maintains resident state, offers materialization separately, constant result representation, arbitrary-precision fallback, and machine/binary-specific profile. Optional no-memory-growth policy limits selected persistent arithmetic buffer bytes. Memory metric excludes transient setup, object overhead and materialized outputs. Different workload, hardware or binary: fallback to native until recalibration.

`bench.py`: 65,539 inputs, same inputs per candidate; 123 workload cases (1..63 input bits for one round; 1..60 for eight), all safe widths through 64, 3,846 candidate width configurations, five shuffled screening repetitions; independent second dataset top candidates and minimum width, 11 repeats. Packed resident timings exclude packing and output unpack; end-to-end includes three input packs, compute and output unpack, preallocated buffers. Third seed in `profile.py`, canonical minimal width for same lanes/word, 21 repeats, >=5% median improvement and >=16/21 paired wins; this heuristic is not a proof of statistical significance. 25 resident choices retained; no end-to-end candidate selected in second dataset. Repeated testing counts are value comparisons, not independent cases. Runtime public API has extra validation, allocations and copying; kernel timing is not full API timing. No globally optimal claim, no exhaustive performance search above 64 bits. Above 64 bits uses Python integers, not specialized GPU kernels. Source V15 archive SHA verified 9/9.
