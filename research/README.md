# Historical UACG research

Each vNN directory preserves the original version's readable sources and documentation. Its evidence.zip stores the original non-source text records (benchmarks, logs, manifests and results); filenames and bytes inside each archive are retained. Some variants are stored under variants/<hash>/ rather than overwriting a different historical file.

Run `python3 tools/restore_evidence.py --version 50` from the repository root to reconstruct a runnable historical workspace under build/research/v50. Use `--version all` to restore all available versions. Never treat historical peak speedups as general or additive performance claims. See docs/MIGRATION.md for scope and gaps.
