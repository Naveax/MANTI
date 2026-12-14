# MANTI / SÜTLAÇ self-host matrix pilot

Research only. No changes to SÜTLAÇ; no MANTI default engine activation.
Owner authorized a read-only SÜTLAÇ experiment on the named self-host branch.

- SÜTLAÇ source 7b3f5d4d358a9a6915f6f51f523b73acae2ad6eb (S218 HEAD).
- MANTI reference c7e5496dbb245a25e9b1887f01216dddf7d44271 (V239).
- Actual STC compiler: S171 ordinary/clock self-host fixed points, reproduced
  from the S218 source using its exact upstream bootstrap prefix. No C compiler
  invoked to compile the application STC sources. The C17 recovery seed is
  used only at the start of the compiler bootstrap.
- S218 latest hosted replay 49318298198 FAILED; do not claim that S218 itself
  or the full language is accepted. S171 ordinary/clock pins MATCH.
- Work-PC WSL2 Ubuntu 24.04, Ryzen 5 2600X, GCC 13.3, pinned CPU 0.

## Reproduction

On Linux x86_64, extract the exact SÜTLAÇ Git archive with LF line endings.
Let UP, BUNDLE, SELFHOST, OUT and REPO be absolute paths. Keep OUT and
SELFHOST fresh. Use PYTHONDONTWRITEBYTECODE=1 to avoid writing upstream
Python caches. Build the upstream recovery seed as its S215 workflow does:

    gcc -std=c17 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -pedantic -O2 \
      -DFIRIN_LOCAL_LIMIT=31 -DFIRIN_ARRAY_LIMIT=16 -DFIRIN_ELEMENT_LIMIT=8192 \
      -DFIRIN_IR_LIMIT=32768 "$UP/experiments/firin-native-v116/firin_v116.c" -o /tmp/firin-seed
    python3 "$UP/experiments/firin-selfhost-seed/test_bootstrap_driver.py" /tmp/firin-seed "$BUNDLE"
    python3 bootstrap.py "$UP" "$BUNDLE" "$SELFHOST"
    python3 pilot.py "$UP" "$SELFHOST" "$OUT/process" "$REPO"
    python3 clock_pilot.py "$UP" "$SELFHOST" "$OUT/clock" "$REPO"
    python3 audit.py "$OUT"

The process pilot reads all runtime A/B entries, validates signed20 ranges
and the periodic B contract where selected, and emits every signed64 result.
Full independent Python integer oracle on every measured execution:
642816 output comparisons and 32 denied cases, 1008 raw observations,
16 profiles. Ordinary STC and C++ results are identical; process latency
includes process launch, input, validation, compute, output. C++ references
use runtime shape/period, one optimized dynamic executable; STC has specialized
shape/period. This is not a fixed-shape, static-link, five-rival acceptance.

Clock pilot is deliberately a separate workload: straight-line runtime
inputs before raw-clock marker; computes all outputs and rolling unsigned
checksum, then writes checksum and elapsed ns. No per-entry validation inside
STC clock kernel; input ranges/period provided by harness. It is diagnostic,
not the full-output production API. C++ reference is same math/checksum,
MANTI V239 additionally prepares B and validates A. 1290 oracle checksum
comparisons, 1230 raw samples, 10 profiles. STC loses to optimized C++ in all
10 clock profiles; direct process advantage is not evidence of kernel speed.

The S171 clock emitter requires exactly one result and one elapsed output;
arbitrary full-output timing/control flow is rejected. MANTI retains its
existing exact implementation and public API. Full memory/ABI bridge, signed
language-level type semantics, five independent compiler rivals, fixed-shape
and static-link controls, hosted tests, and physical GPU remain NOT_MEASURED.
No fivefold credit or production acceptance. Raw local evidence retained.
