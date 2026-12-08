# UACG V17 — exact adaptive integer arithmetic

Continuation of V16, whose archived manifest was checked 16/16. CPU research, not an integrated GPU renderer. No CUDA device or nvcc in this environment. No power measurement. The tested chain is unsigned exact `x=(3*x+b)>>1`. The intermediate bound includes the value before shifting: for maximum M=(1<<bits)-1, start h=M and iterate z=3*h+M, h=z//2; reserve peak.bit_length(). Scalar multiply by 3 cannot carry across lanes when the bound holds; a per-lane mask clears the bit crossing each boundary on right shift. Variable multiply uses masked shift/add; division uses restoring division with two extra lane bits, nonzero divisors, padded divisor lanes set to 1. C ABI assumes trusted buffers, legal widths, correct output capacity and bounds. Do not pass unvalidated external inputs. Division/multiply microkernels are not yet part of public selector. LUT division is valid for nonzero denominators and bounded inputs only.

Build on x86-64-v3/AVX2 Linux, Python 3 + NumPy:

```
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC packed.cpp -o libpacked.so
g++ -O3 -march=x86-64-v3 -std=c++17 -shared -fPIC lut.cpp -o liblut.so
python bench.py
python narrow.py
python wide.py
python confirm.py
python test_selector.py
python lut_test.py
```

`bench.py`: 119 scenarios, 3607 first-pass valid widths through 64, 32771 elements, independent retests. `narrow.py`: stronger minimal standard-width baseline for multiply/divide; b=1 known divisor 1 and multiplier 1 use copy/zero. `wide.py`: 5135 configurations; exhaustive candidate lane widths through 256 where legal, additional selected widths above and group sizes 1/2/4/8/16. Python integer groups, reference Python integer loop; no claims against GMP or GPU. Eight rounds. 257 elements. End-to-end includes packing and unpacking but excludes external API validation; profile only measured workloads, no global optimum guarantee. `confirm.py`: independent third seed, >=5% median benefit and >=16/21 paired wins. This is a practical heuristic, not formal statistical significance. Timing fluctuations possible. `selector.py`: safe unsigned chain, constant/native/packed64/packed_big/bigint, hardware/source/binary-specific profile, fallback on mismatch, no fixed bigint width ceiling other than resources, exact integer result. The selector computes bounds from actual validated input; repeated compute uses original immutable-by-convention prepared inputs (not recurrent state). Public validation/allocation/copy costs not included in kernel benchmarks. `no_memory_growth` compares native/packed buffer bytes, not full peak process memory; wide packing disabled under this policy. `test_selector.py`: repeated checks up to 262144 input bits, including arbitrary-precision fallback; that width is correctness only, not a benchmark search. `lut_test.py`: alternative table-based division vs narrow native and packed, including one packed conversion path (pre-expanded uint64 buffers; not complete public API); setup of lookup table is excluded. `policy.json`: separate memory-policy checks. The previous V16 archive is included unchanged. Results count value comparisons, including repeated comparisons of the same inputs. Sources and raw measurement data included; no binaries shipped. Rebuild and recalibrate on target hardware.
