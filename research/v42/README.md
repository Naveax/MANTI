# UACG V42 — resident chain integration and target CUDA benchmark

Research prototype, not a production GPU release. V37 (28 hashes) and V41 (35 hashes) archives verified; three original headers extracted unchanged. V42 integrates their SIMD word affine and GMP packed-wide operations into a single exact unsigned recurrence, not all earlier DAG/geometry/rational engines. For x,y <= 2^b-1, each stage x=(3*x+y)>>2 preserves the b-bit bound, and its intermediate fits b+2 bits. This proves no cross-lane carry. It also makes 1-bit inputs a simple AND after any positive depth. No float reassociation or approximate quantization.

## Build and tests (Linux x86-64, AVX2, GCC, 64-bit GMP limbs)
```
g++ -O3 -march=x86-64-v3 -std=c++17 cpu.cpp -lgmpxx -lgmp -o cpu
./cpu 42 > train.csv
./cpu 43 > hold.csv
./cpu 42 wide > wide_train.csv
./cpu 45 wide > wide_hold.csv
python policy42.py
# frozen.txt and wide_frozen.txt record the selected candidate identities, before the stronger tests.
g++ -O3 -march=x86-64-v3 -std=c++17 strong.cpp -lgmpxx -lgmp -o strong
for s in 47 48 49; do ./strong $s < frozen.txt > simd$s.csv; done
python finalize.py
g++ -O3 -march=x86-64-v3 -std=c++17 wide_strong.cpp -lgmpxx -lgmp -o wide_strong
for s in 50 51 52; do ./wide_strong $s < wide_frozen.txt > wide_strong$s.csv; done
python finalize_wide.py
python generate_policy.py
g++ -O3 -march=x86-64-v3 -std=c++17 engine_test.cpp -lgmpxx -lgmp -o engine_test
./engine_test
g++ -O1 -g -march=x86-64-v3 -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer engine_test.cpp -lgmpxx -lgmp -o engine_san
ASAN_OPTIONS=detect_leaks=1 ./engine_san
```

87 workloads: 66 narrow (11 bit widths, 2 sizes, 3 depths) and 21 wide (7 widths, 1 size, 3 depths). 8,604 narrow candidates per full seed (all legal widths to 64, 3 execution modes), 105 wide candidates per seed (five nearby widths); total 17,418 completed candidate runs for two seeds each. 55 frozen narrow candidates x 3 stronger seeds, 18 frozen wide candidates x 3 stronger seeds. Initial third narrow sweep timed out; incomplete_hold2.csv retained for audit only and excluded from policy. strong47/48/49.csv were an intermediate weaker baseline without explicit native AVX2 and are excluded from final acceptance. Final reference includes native explicit AVX2, static depth specialization, stable-value early stop and AND specialization. Wide final baseline includes object GMP and two independent fixed-limb mpn orders, taking fastest. Only profiles that meet 5% margin across both initial and all three stronger measurements plus conservative payload bound accepted. Timings are medians, fixed order (not randomized), one CPU process. No claim of statistical significance beyond these repetitions. Very short sub-microsecond timings are especially noisy. Binary peak not comparable to an optimal tightly packed bitset baseline.

Resident narrow 19/66 accepted (36 eligible by memory); one-shot pack/unpack 0/66. Wide resident 18/21 accepted (18 eligible), wide conversion time NOT measured. Narrow maximum non-binary min of strong measurements 1.90x; wide 7.85x for 65-bit 1027 values depth 1. Binary 5.50x against native UINT8 AND at 4099 values, 32 nominal steps algebraically removed; not a general arithmetic speedup. Data payload only; excludes allocator and process RSS. No GPU measurements. GPU tools absent locally. Online NAVEAX unavailable. No remote device was modified.

## API
`NarrowPlan<T>` and `WidePlan` in engine42.hpp share constructor/run/output pattern. Explicit resident_profile=true opts into measured host profile; unknown shapes, one-shot default or insufficient packed payload budget select normal path. Budget is a ceiling for packed candidate, not a hard global memory cap. Inputs are copied/moved at preparation; output() materializes independent values, so resident timing excludes that copy. Profile acceptance is machine-specific, not a universal optimum; validate on deployment hardware. Narrow supports unsigned <=62 bits, wide API unsigned up to 1048576 bits (explicit resource limit), not signed/rational general DAG. Wide raw plan assumes checked packing and bounded operations. CPU API regression: 174 scenarios, 37 packed selections, 4,953,108 comparisons, 5 invalid cases rejected; ASan/UBSan same tests passed. This doesn't include GPU tests or ThreadSanitizer.

## CUDA target test (not compiled/run here)
On RTX 3080 Windows with CUDA Toolkit and MSVC environment, run `powershell -ExecutionPolicy Bypass -File .\run_gpu.ps1` from an authorized test account (no install, admin, or production change required). Or `nvcc -O3 -std=c++17 -arch=sm_86 gpu.cu -o uacg42_gpu.exe`. Program rejects non-RTX3080 unless explicitly overridden. Runs native staged vs fused plus packed staged vs fused; 1-bit AND reference, block sizes 32 to device max in increments of 32; one representative per equivalent word-lane count, same random data. Separate CUDA event kernel time and host wall H2D/D2H/total transfer (allocated buffers, host pack/unpack NOT included). All outputs compared on host to exact reference. Run seeds 42 and 43; `python gpu_select.py` compares candidates against fastest native in each seed. No GPU selection file is fabricated. Tensor Core, physical CUDA verification, energy, RSS, arbitrary math, and full DAG/geometry integration remain open. CUDA source and PowerShell script are uncompiled/unexecuted. No GPU performance numbers.
