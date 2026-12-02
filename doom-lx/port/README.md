# Doom on Qwenputer

DoomGeneric ports for RISC-V machines compiled into the weights of transformer models.

**Origin.** This engine started as a fork of
[Franzferdinan51/qwenputer-doom](https://github.com/Franzferdinan51/qwenputer-doom). It was
developed as `ash-eriga/qwenputer-doom` and is vendored here, in Doom-On-Qwen's `doom-lx/port`,
from that repository's commit `a2277f0`. The current work targets the LX machine of
[linuxformer](https://github.com/itsrealranky/linuxformer). The measured in-weights run and the
step-by-step reproduction are described in the [Doom-On-Qwen README](../../README.md).

## Status: E1M5 running inside the model

On 2026-12-02, Doom E1M5 ran sequentially inside a 23-layer Qwen3.5-architecture model
(`Qwen3_5ForCausalLM`) on one NVIDIA RTX PRO 6000 Blackwell GPU. Every gameplay token was the
model's own argmax fed back as its next input: no teacher forcing, no proposer model and no
chunked verification in the generation loop. The boot was not generated on the GPU; the machine
state at frame 1 was computed on CPU and injected.

| fact | value |
|---|---:|
| map | E1M5, shareware `doom1.wad`, unmodified gameplay |
| input | fixed autopilot key schedule baked into the guest |
| frames generated | 120 (`frame-0002` … `frame-0121`) |
| tokens, frames 2–121 | 49,752,167 |
| tokens generated in the run | 49,800,000 (the target overshoots frame 121 slightly) |
| correctness | 120/120 frames byte-identical to the CPU reference; 49,800,000/49,800,000 inputs checked |
| circuit | 23 layers, 3,572 dims, 258 heads, hidden 3,840 |
| speed | 4,660.1 tokens/s in the kernel, 4,609.1 tokens/s wall |
| GPU time | 10,804.7 s for the final attempt |
| guest ELF | path-neutral rebuild `doom-e1m5-every2.elf`, sha256 `2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4` |
| emitted weights | `packed.pt`, 4,244,154,585 bytes, sha256 `025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712` |

The machine is the linuxformer LX machine: an **RV32IMA** RISC-V machine. The A extension is real
in the circuit (`misa` bit A is set and the AMO/LR/SC units exist). This Doom guest is compiled
with `-march=rv32im` and its ELF attributes contain no A-extension instructions; that is a guest
build choice, not the machine's ISA. The LX machine does not implement Zba. References to
RV32IM+Zba in older text belong to the original Qwenputer machine, not to this LX run.

`REPORT-E1M5-EVERY2.md` is the build report for this guest: memory sizing, the E1M5 WAD pruning,
LF_EVERY=2, exact token counts and CPU-reference comparisons.

## Building the E1M5 guest from source

Requirements:

- a `riscv64-unknown-elf` GCC/binutils toolchain and picolibc (on Debian/Ubuntu:
  `gcc-riscv64-unknown-elf` and `picolibc-riscv64-unknown-elf`); the reference build used GCC
  14.2.0 (package `14.2.0+19`), binutils 2.42 and picolibc 1.8.9 built from source on x86-64
  Linux. Debian 13's picolibc 1.8.10 package builds an ELF with a different sha256
- Python 3 for the WAD pruner
- shareware `doom1.wad` v1.9 (4,196,020 bytes, MD5 `f0cefca49926d00903cf57551d901abe`) at
  `build/doom1.wad`

```sh
./get-doomgeneric.sh
(cd doomgeneric && git apply ../port-lf/doomgeneric-lf.patch)
mkdir -p build
cp /path/to/doom1.wad build/doom1.wad

# If the toolchain is not installed in the default location, put it on PATH and set PICO to the
# picolibc prefix (the prefix that contains include/ and lib/).
MAP=5 EVERY=2 RAM_SIZE=0x1fb340 ZONE=0x46000 \
  EXTRA_CFLAGS='-DQWEN_SCHEDULE_TABLE' ./port-lf/build_fast.sh

sha256sum build/doom-lf-fast.elf
# expected: 2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4
```

This is the exact build configuration of the published run. `build_fast.sh` maps the checkout
root to a fixed-width neutral prefix and strips non-loaded debug sections, so the ELF is
byte-reproducible across checkout paths with the reference toolchain.

The GPU validation itself executed the earlier build E1, sha256 `f8b1858481e158b36378c49a18ada0bdf25ff927ca6e73c51a0103062c9ff320`. The published artifact is
the path-neutral rebuild E2, sha256 `2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4`. E1 and E2 have the same entry point, program headers,
section layout and `.text`; their loaded bytes differ only inside two fixed-width `__FILE__`
strings in `.rodata` (140 differing bytes total). An instrumented reference-emulator run from reset
through frame 121 executed 38,400,713 instructions for each ELF and counted zero reads of those
strings. Both runs produced all 120 oracle frames with identical per-frame instruction counts. The
comparison is reproduced by `tools/compare_elf.py` in the Doom-On-Qwen repository. Re-emitting the
weights from E2 produces a byte-identical `packed.pt`: the emitted file contains circuit weights,
not the injected machine snapshot. Initial RAM is loaded by the host when a session starts, so the
never-read string bytes cannot affect the generated token stream.

## GPU validation setup

`port-asm/integration/gpu/setup_gpu.sh` prepares the Python/CUDA stack, the vendored LX source
and prebuilt assets. For this run use:

```sh
RES=e1m5 bash port-asm/integration/gpu/setup_gpu.sh --no-check
```

The `e1m5` case expects the `doom-e1m5-every2.elf`, `packed-e1m5.pt` and `playpal.wad` release
assets and prints the `mega_check.py` command with the run's framebuffer, boot-frame and
pair-layer settings. The full reproduction in Doom-On-Qwen can also build the ELF and emit the
weights locally instead of downloading them.

## The original Qwenputer port

The original port in `port/` targets the first Qwenputer machine (RV32IM+Zba, distinct from the
LX machine above). It booted and played on the project's reference machine: 60M instructions,
zero faults, title screen, menu navigation via scripted input, E1M1 loaded and rendering.

![Title screen rendered by the guest CPU](docs/title.svg)
![E1M1 rendered by the guest CPU](docs/e1m1.svg)

`native/fastemu.c` executes the same reference semantics without constructing the token trace.
It is a test accelerator only; the in-weights circuit is the target.

## Layout

- `port-lf/` — the LX DoomGeneric port, E1M5 build, WAD pruner, exact-frame tools and reports
- `port-asm/` — assembly cost probes, the weight emitter wrapper and the GPU megakernel harness
- `port/` — the original Qwenputer platform layer shared by the LX port
- `native/` — fast CPU emulators used to produce and check reference frames
- `oracle/` — reference frames for the original E1M1 shakeout
- `live/` — watchable/playable fastemu front end
- `PAGING-DESIGN-NOTES.md` — why host paging cannot work for the original circuit
- `doomgeneric/` — upstream doomgeneric, fetched by `get-doomgeneric.sh` and patched locally;
  GPL-2.0, © id Software / Chocolate Doom contributors

## Credits

- linuxformer: itsrealranky — the LX machine and megakernel lineage (MIT)
- Qwenputer: divagr1925 — the CPU-in-weights design this builds on (MIT)
- doomgeneric: ozkl; Doom © id Software (GPL-2.0)
- Original fork: Franzferdinan51/qwenputer-doom
- Port: Duckets + Juno 🦆
