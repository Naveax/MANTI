# V58 exact CUDA research backend
Independent from V57 calibration; existing CPU and historical CUDA paths unchanged. A 128-thread shared-memory tiled all-pairs CUDA kernel calculates each output independently without atomics or floating point. It computes the native integer contact force of V50, not rational conversion, integration, collision impulses or a complete simulation. Strict radius condition and coordinate bound |x|<=2^40, 1<=R<=2^20, N*4*R^3<=INT64_MAX. Axis reject before squaring. Force unit remains stiffness/scale^3 outside the backend. Host input validation occurs before allocation and launch; CUDA failures throw. Empty input returns empty. CPU grid remains the default.
Standalone host build:
```sh
cmake -S backends/cuda/v58 -B build-v58 -DMANTI_V58_NATIVE_PARITY=ON
cmake --build build-v58
ctest --test-dir build-v58 -V
```
CUDA build:
```sh
cmake -S backends/cuda/v58 -B build-cuda -DMANTI_CUDA_ENABLE=ON
cmake --build build-cuda
ctest --test-dir build-cuda -V
```
Default CUDA architectures 75,86,89; override CMAKE_CUDA_ARCHITECTURES if necessary. No global ISA changes or default GPU selection. GPU test explicitly skips without a usable CUDA device/driver; CUDA compilation alone is not GPU execution evidence. Host fixtures check exact directed oracle, V50 native grid parity, strict boundary, extreme coordinates, empty scenes and partial tile lengths. The CUDA backend is synchronous and allocates/copies per call; O(N^2) algorithm is a correctness baseline, not a replacement for grid/incremental CPU or GPU performance acceptance. V59 will investigate persistent buffers and spatial candidates. No local NVCC or NVIDIA device was available in the development container; CI results pending.
