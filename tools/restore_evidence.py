#!/usr/bin/env python3
"""Restore verified historical research snapshots without modifying tracked sources."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="50", help="legacy version number or all")
    args = parser.parse_args()
    index = json.loads((ROOT / "docs/migration-index.json").read_text())
    versions = index["versions_found"] if args.version == "all" else [int(args.version)]
    records = {entry["path"]: entry for entry in index["evidence"]}
    for version in versions:
        if version not in index["versions_found"]:
            parser.error(f"version {version} was not recovered")
        src = ROOT / "research" / f"v{version:02}"
        archive = src / "evidence.zip"
        key = archive.relative_to(ROOT).as_posix()
        record = records[key]
        if digest(archive) != record["sha256"]:
            raise RuntimeError(f"evidence digest mismatch: {archive}")
        out = ROOT / "build" / "research" / src.name
        if out.exists():
            raise FileExistsError(f"refusing to overwrite existing workspace: {out}")
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            if len(names) != record["count"] or len(set(names)) != len(names):
                raise RuntimeError("unexpected evidence entries")
            for name in names:
                p = PurePosixPath(name)
                if p.is_absolute() or ".." in p.parts or "\\" in name or name.endswith("/"):
                    raise RuntimeError(f"unsafe evidence path: {name}")
                if (src / Path(*p.parts)).exists():
                    raise RuntimeError(f"evidence would overwrite source: {name}")
            if z.testzip() is not None:
                raise RuntimeError("corrupt evidence ZIP")
            shutil.copytree(src, out, ignore=shutil.ignore_patterns("evidence.zip"))
            for name in names:
                dest = out / Path(*PurePosixPath(name).parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as f:
                    f.write(z.read(name))
        print(f"Restored {out.relative_to(ROOT)}: {len(names)} evidence files")

if __name__ == "__main__":
    main()
