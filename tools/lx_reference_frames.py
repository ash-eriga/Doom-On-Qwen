#!/usr/bin/env python3
"""Step the LX reference machine on CPU and write PNG frames for an ELF.

    python tools/lx_reference_frames.py --engine ENGINE --lxsrc LXSRC \
        --elf doom-e1m5-every2.elf --wad doom1.wad --out frames --last 2

This is the reference side of the run, not the model. It is a small CPU correctness check: the
PNG encoding is the same deterministic encoding used by mega_check.py.
"""
import argparse
import struct
import sys
import zlib
from pathlib import Path

RAM_BASE = 0x80000000


def palette(wad: Path) -> bytes:
    data = wad.read_bytes()
    n, directory = struct.unpack_from("<II", data, 4)
    for i in range(n):
        off, size, name = struct.unpack_from("<II8s", data, directory + 16 * i)
        if name.rstrip(b"\0") == b"PLAYPAL":
            return data[off:off + 768]
    raise SystemExit(f"{wad}: PLAYPAL lump not found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--lxsrc", type=Path, required=True)
    ap.add_argument("--elf", type=Path, required=True)
    ap.add_argument("--wad", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--first", type=int, default=2)
    ap.add_argument("--last", type=int, default=2)
    a = ap.parse_args()

    gpu = a.engine / "port-asm" / "integration" / "gpu"
    integration = a.engine / "port-asm" / "integration"
    for p in (gpu, integration):
        sys.path.insert(0, str(p))
    from packed_model import add_lxsrc, load_elf_config, make_initial_machine

    def png_bytes(indices: bytes, width: int, height: int, pal: bytes, scale: int = 1) -> bytes:
        rows = []
        for y in range(height):
            line = b"".join(pal[3 * v:3 * v + 3] * scale
                            for v in indices[y * width:(y + 1) * width])
            rows.extend([b"\0" + line] * scale)

        def chunk(tag: bytes, data: bytes) -> bytes:
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        w, h = width * scale, height * scale
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b""))

    add_lxsrc(a.lxsrc)
    elf, cfg = load_elf_config(a.elf)
    m = make_initial_machine(elf, cfg)
    fc_off = int(cfg["symbols"]["qwen_frame_count"]["offset"])
    sy = cfg["symbols"]
    fb_cfg = cfg["framebuffer"]
    width, height = fb_cfg["width"], fb_cfg["height"]
    pal = palette(a.wad)
    a.out.mkdir(parents=True, exist_ok=True)

    def fb_offset() -> int:
        for name in ("I_VideoBuffer", "DG_ScreenBuffer"):
            if name in sy:
                off = int(sy[name]["offset"])
                addr = int.from_bytes(m.ram[off:off + 4], "little")
                if addr >= RAM_BASE:
                    return addr - RAM_BASE
        raise SystemExit("no framebuffer pointer symbol found")

    steps = 0
    written = []
    while not m.halted:
        before = int.from_bytes(m.ram[fc_off:fc_off + 4], "little")
        m.step()
        steps += 1
        after = int.from_bytes(m.ram[fc_off:fc_off + 4], "little")
        if after != before and a.first <= after <= a.last:
            off = fb_offset()
            indices = bytes(m.ram[off:off + width * height])
            png = png_bytes(indices, width, height, pal, scale=2)
            path = a.out / f"frame-{after:04d}.png"
            path.write_bytes(png)
            written.append((after, steps, path.name))
        if after >= a.last:
            break
        if steps > 20_000_000:
            raise SystemExit(f"frame {a.last} not reached after {steps} instructions")
    for frame, count, name in written:
        print(f"frame {frame}: {count} reference instructions, wrote {name}")
    if len(written) != a.last - a.first + 1:
        raise SystemExit(f"wrote {len(written)} frames, expected {a.last - a.first + 1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
