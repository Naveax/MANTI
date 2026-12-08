# V51 migration record

The UACG research project is now MANTI. This migration recovered 44 historical version directories (V6–V12 and V14–V50), comprising 1,051 text source, documentation, and evidence files. V1–V5 and V13 were not found in the accessible archives. No missing source is reconstructed or claimed to exist.

- 559 historical source/documentation files are directly readable under research/; 3 CUDA convenience copies are under backends/cuda/experimental/.
- 492 original measurement, manifest, and log files are preserved byte-for-byte inside 44 flat per-version evidence ZIPs. These are not nested release archives.
- 968 original manifest records matched, including the V8 archived_v7_zip alias. The complete pre-metadata Git tree was independently reconstructed locally and matched the remote tree SHA 715de8a8c944bef2f9db8ee8f71f7a932b895824 (628 files).
- The first runnable migration core passed all three local CTest groups and GitHub Actions run 48060913363 for 63d5aeae180cd10ed1aeb200aee77c63878d1523.

The source inventory and evidence SHA-256 values are in migration-index.json. Original version directories are historical snapshots: duplicate code, failed experiments, logs and superseded profiles are intentionally retained. Generated executables, shared libraries and redundant nested ZIPs were omitted. A pattern-based credential/personal-path scan found no matches in the migrated text; this is not a comprehensive security audit.

The active build is a V50 LP64 Linux research core. Earlier components are preserved rather than falsely presented as integrated. CUDA is not physically validated, and Windows support is not yet accepted. No open-source license is selected.
