#!/usr/bin/env python3
"""Check the 120 PNG frames of the E1M5 in-weights run against their MD5 manifest.

    python oracle/check_frames.py <frames-dir>

The directory must contain frame-0002.png through frame-0121.png. The checker hashes the exact
PNG file bytes, not decoded pixels; it exits 0 only when all 120 files are present and match.
"""
import argparse
import hashlib
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frames", type=Path)
    ap.add_argument("--manifest", type=Path,
                    default=Path(__file__).with_name("e1m5-frames.md5"))
    args = ap.parse_args()

    want = {}
    for line in args.manifest.read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            want[name.strip()] = digest
    expected = [f"frame-{i:04d}.png" for i in range(2, 122)]
    if sorted(want) != expected:
        print(f"manifest must contain exactly frame-0002.png..frame-0121.png; got {len(want)} entries")
        return 2

    bad, missing = [], []
    for name in expected:
        path = args.frames / name
        if not path.is_file():
            missing.append(name)
        elif hashlib.md5(path.read_bytes()).hexdigest() != want[name]:
            bad.append(name)
    ok = len(expected) - len(bad) - len(missing)
    print(f"{ok}/{len(expected)} frames match {args.manifest.name}")
    for name in bad:
        print(f"  MISMATCH {name}")
    for name in missing:
        print(f"  MISSING  {name}")
    return 0 if ok == len(expected) else 1


if __name__ == "__main__":
    sys.exit(main())
