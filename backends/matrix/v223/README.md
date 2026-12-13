# V223 — singleton cold bulk initialization research

Motivation: V222 same-run 256x256 profile 4 batch1 regressed to 204760 ns vs 33661 ns on EPYC 9V74 and 113825 vs 34746 ns on Xeon 6975P-C. Root cause is not established. Experiment replaces per-row cold vector inserts with one bulk zero construction plus exact scatter, and uses the existing exact biased bound for A validation. Warm clearing/scatter is retained; admission ordering and prior tiny periodic kernel remain unchanged. No production routing change.

All original fixture seeds and controls retained; adds V222 control (45 warm / 32 real batch routes), historical V222 regression and independent structured singleton/zero GMP fixtures. Expected counts: 38880 warm + 36864 batch = 75744 raw samples, 196608 full preflight calls across two normal compiler jobs. No performance acceptance until same-run artifacts are verified. Physical GPU NOT_RUN.
