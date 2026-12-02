#!/usr/bin/env python3
"""Extract PLAYPAL from doom1.wad into a minimal single-lump WAD for PNG colours."""
import struct
import sys
from pathlib import Path

if len(sys.argv) != 3:
    raise SystemExit("usage: make_playpal_wad.py doom1.wad playpal.wad")
src, dst = map(Path, sys.argv[1:])
data = src.read_bytes()
if data[:4] not in (b"IWAD", b"PWAD"):
    raise SystemExit(f"{src}: not a WAD")
count, directory = struct.unpack_from("<II", data, 4)
for i in range(count):
    off, size, name = struct.unpack_from("<II8s", data, directory + 16 * i)
    if name.rstrip(b"\0") == b"PLAYPAL":
        lump = data[off:off + size]
        out = bytearray(b"PWAD" + struct.pack("<II", 1, 12 + len(lump)) + lump)
        out += struct.pack("<II8s", 12, len(lump), b"PLAYPAL\0")
        dst.write_bytes(out)
        print(f"wrote {dst} ({len(out)} bytes)")
        break
else:
    raise SystemExit(f"{src}: PLAYPAL not found")
