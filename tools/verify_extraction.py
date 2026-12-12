#!/usr/bin/env python3
"""Check retained source hashes without modifying either source tree."""

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-originals", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "docs/source_manifest.json").read_text())
    checked = 0
    for record in manifest["files"]:
        target = root / record["path"]
        if sha256(target) != record["release_sha256"]:
            raise SystemExit(f"Release file changed: {record['path']}")
        if record["byte_identical"]:
            assert record["release_sha256"] == record["source_sha256"], record["path"]
        if args.check_originals:
            source_name, relative = record["source"].split("/", 1)
            source = Path(manifest["source_roots"][source_name]) / relative
            if sha256(source) != record["source_sha256"]:
                raise SystemExit(f"Original file changed: {source}")
        checked += 1
    print(json.dumps({"checked_files": checked, "originals_checked": args.check_originals,
                      "unchanged_modules": sum(r["byte_identical"] for r in manifest["files"])}, indent=2))


if __name__ == "__main__":
    main()
