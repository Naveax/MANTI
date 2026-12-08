# UACG V15 — targeted 4–16 bit sweep

Previous V14 archive preserved. CPU experiments only (AMD EPYC 9V74 virtual environment), GCC C++17 x86-64-v3/AVX2. No CUDA execution or energy measurement. Not integrated into the main runtime or V14 codec yet.

```
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC widths.cpp -o libwidths.so
python bench.py
python avx_bench.py
```

Each minimum input width 4..16 has same inputs across candidates for a given size. Storage widths minimum..16; exact unsigned addition execution lane widths minimum+1..17, packed in uint64 words. Native baseline uses smallest standard input and output types. 91 storage and 91 execution configurations per size, 2 sizes; 9 shuffled timing repetitions. AVX2 test uses separate seeded data, 91 storage configurations per size, 11 shuffled repetitions. Both report medians; fastest measured candidates are not guaranteed statistically significant. Packed resident add excludes conversion; storage timing includes pack and unpack separately, not actual transfers. Dense byte counts exclude headers; lane bytes include padding. Scalar decode uses 128-bit group packing; AVX2 uses broadcast/shuffle/variable shift, with bounded scalar tail. Input range is a caller precondition, native APIs assume validated sizes and little-endian host. Not a safe public codec for untrusted input. Re-run for other hardware.

255591570 exact value comparisons in bench.py; 238594252 in avx_bench.py (including short tails); total 494185822, zero mismatches observed. Counts include repeated values across formats, not independent test cases. CPU timings are not GPU measurements. No universal fastest width is established; lane widths with equal number of lanes execute the same add kernel and timing differences may be noise. No full renderer test.
