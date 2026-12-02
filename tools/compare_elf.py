#!/usr/bin/env python3
"""Compare the loaded bytes of the E1M5 E1/E2 guest ELFs.

The check is intentionally strict: program headers, section addresses/sizes, entry point and
.text must be identical, and every differing loaded byte must lie inside the two fixed-width
__FILE__ strings in .rodata. It exits nonzero otherwise and writes machine-readable JSON.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

RAM_BASE = 0x80000000
# r_data.c and w_wad.c __FILE__ strings, excluding their terminating NULs. These addresses are
# fixed by the E1M5 linker layout and have the same lengths in E1 and E2.
DIFF_WINDOWS = [
    (0x8003E1A0, 0x8003E20C, "r_data.c __FILE__"),
    (0x8003E844, 0x8003E8AF, "w_wad.c __FILE__"),
]
SHF_ALLOC = 2


def parse(path: Path):
    b = path.read_bytes()
    if b[:4] != b"\x7fELF" or b[4] != 1:
        raise SystemExit(f"{path}: not an ELF32 file")
    entry = struct.unpack_from("<I", b, 0x18)[0]
    phoff = struct.unpack_from("<I", b, 0x1C)[0]
    shoff = struct.unpack_from("<I", b, 0x20)[0]
    phentsize, phnum = struct.unpack_from("<HH", b, 0x2A)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x2E)
    segments = []
    for i in range(phnum):
        typ, off, va, pa, filesz, memsz, flags, align = struct.unpack_from(
            "<8I", b, phoff + i * phentsize)
        if typ == 1:
            segments.append({"vaddr": va, "offset": off, "filesz": filesz, "memsz": memsz,
                             "flags": flags, "bytes": b[off:off + filesz]})
    raw = []
    for i in range(shnum):
        raw.append(struct.unpack_from("<10I", b, shoff + i * shentsize))
    shstr = raw[shstrndx][4] if shstrndx < len(raw) else 0

    def cstr(pos):
        return b[pos:b.index(b"\0", pos)].decode("utf-8", "replace")

    sections = {}
    for name_off, typ, flags, addr, off, size, link, info, align, entsize in raw:
        if not name_off:
            continue
        name = cstr(shstr + name_off)
        sections[name] = {"addr": addr, "offset": off, "size": size, "flags": flags,
                          "bytes": b[off:off + size] if typ != 8 else b""}
    return {"entry": entry, "segments": segments, "sections": sections, "path": str(path)}


def diff_ranges(va, x, y):
    out = []
    start = None
    for i in range(min(len(x), len(y))):
        if x[i] != y[i] and start is None:
            start = i
        elif x[i] == y[i] and start is not None:
            out.append((va + start, va + i))
            start = None
    if start is not None:
        out.append((va + start, va + min(len(x), len(y))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("e1", type=Path)
    ap.add_argument("e2", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    e1, e2 = parse(a.e1), parse(a.e2)
    errors = []
    if e1["entry"] != e2["entry"]:
        errors.append(f"entry differs: {e1['entry']:#x} vs {e2['entry']:#x}")
    meta1 = [(s["vaddr"], s["offset"], s["filesz"], s["memsz"], s["flags"]) for s in e1["segments"]]
    meta2 = [(s["vaddr"], s["offset"], s["filesz"], s["memsz"], s["flags"]) for s in e2["segments"]]
    if meta1 != meta2:
        errors.append(f"PT_LOAD metadata differs: {meta1!r} vs {meta2!r}")
    for name in (".text", ".rodata", ".sdata", ".data"):
        s1, s2 = e1["sections"].get(name), e2["sections"].get(name)
        if not s1 or not s2:
            errors.append(f"missing section {name}")
            continue
        if (s1["addr"], s1["size"], s1["flags"]) != (s2["addr"], s2["size"], s2["flags"]):
            errors.append(f"{name} layout differs")
    if e1["sections"].get(".text", {}).get("bytes") != e2["sections"].get(".text", {}).get("bytes"):
        errors.append(".text bytes differ")

    ranges = []
    if len(e1["segments"]) == len(e2["segments"]):
        for s1, s2 in zip(e1["segments"], e2["segments"]):
            if len(s1["bytes"]) == len(s2["bytes"]):
                for lo, hi in diff_ranges(s1["vaddr"], s1["bytes"], s2["bytes"]):
                    file_lo = s1["offset"] + (lo - s1["vaddr"])
                    file_hi = s1["offset"] + (hi - s1["vaddr"])
                    ranges.append({"mem_start": lo, "mem_end": hi, "bytes": hi - lo,
                                   "file_start": file_lo, "file_end": file_hi})
    outside = []
    for r in ranges:
        if not any(lo <= r["mem_start"] and r["mem_end"] <= hi for lo, hi, _ in DIFF_WINDOWS):
            outside.append(r)
    if outside:
        errors.append("differences outside the two __FILE__ strings: "
                      + json.dumps(outside, indent=2))
    result = {
        "e1": e1["path"], "e2": e2["path"],
        "entry": f"{e1['entry']:#x}",
        "load_segments": [{"vaddr": f"{s['vaddr']:#x}", "filesz": s["filesz"],
                           "memsz": s["memsz"], "offset": f"{s['offset']:#x}"}
                          for s in e1["segments"]],
        "diff_byte_count": sum(r["bytes"] for r in ranges),
        "diff_ranges": [{**r, "mem_start": f"{r['mem_start']:#x}", "mem_end": f"{r['mem_end']:#x}",
                         "file_start": f"{r['file_start']:#x}", "file_end": f"{r['file_end']:#x}"}
                        for r in ranges],
        "diff_windows": [{"mem_start": f"{lo:#x}", "mem_end": f"{hi:#x}", "name": name}
                         for lo, hi, name in DIFF_WINDOWS],
        "errors": errors,
    }
    text = json.dumps(result, indent=2) + "\n"
    if a.json:
        a.json.write_text(text)
    print(text, end="")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
