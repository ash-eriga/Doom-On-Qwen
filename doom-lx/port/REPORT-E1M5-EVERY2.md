# E1M5 every-2 guest report

## Result

The GPU-validated ELF was `../guestprof/doom-e1m5-every2.elf` (E1). The published path-neutral rebuild is E2:

- E1 size 1,839,516 bytes; E2 size 1,625,400 bytes (debug sections stripped)
- E1 sha256 `f8b1858481e158b36378c49a18ada0bdf25ff927ca6e73c51a0103062c9ff320`; E2 sha256 `2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4`
- `RAM_SIZE=0x1fb340` (2,077,504 bytes), `TEXT_END=0x38000`, `ZONE=0x46000`
- circuit: **23 layers, 3,572 dims, 258 heads** (`ffn_units=36,719`, `max_units=8,102`, `max_heads=16`)
- fastemu: **frame 121 reached, kills=1, leveltime=210, no machine fault** in 38,400,713 instructions
- fast-vs-REF framebuffer comparison, frames 1..121: **0 differing frames**; traces byte-identical
- exact lx.ref tokens: frame 1/boot **6,732,595**; frames 2..121 **49,752,167**; max gameplay frame **638,152** at frame 91

## Commits

Branch `e1m5`, local only:

- `1df289a port-lf: generalize WAD pruning by map` (pre-existing)
- `364d286 port-lf: document E1M5 memory blocker` (pre-existing)
- `b26e217 port: align baked schedule poke with fastemu`
- `2f11381 port-lf: make frame stride a build knob`

`b26e217` changes `qwen_apply_schedule` from `qwen_frame_count + 1 >= frame` to
`qwen_frame_count >= frame`. Its commit message records the parent's evidence: with the fix, the
baked-schedule build's trace columns 1-12 equal the fastemu `--script` run for all 122 frames.

`LF_EVERY` is now a real `build_fast.sh` knob, `EVERY` (default 1). Byte identity of the default
E1M1 build was checked before and after that edit: both builds produced
`build/doom-lf-fast.elf` sha256
`6958ab3e1115c88b6870b6a253afec38fe7f7a38d5e385ef4d6ba34c19b4b749`.

## Build

Environment:

```sh
export PATH="$RISCV_TOOLCHAIN/bin:$PATH"
export PICO="$RISCV_PICOLIBC"
```

Final fast ELF (now path-neutral):

```sh
MAP=5 EVERY=2 RAM_SIZE=0x1fb340 ZONE=0x46000 \
  EXTRA_CFLAGS='-DQWEN_SCHEDULE_TABLE' ./port-lf/build_fast.sh
cp build/doom-lf-fast.elf ../guestprof/doom-e1m5-every2.elf
```

Section sizes:

| section | bytes |
|---|---:|
| `.text` | 192,428 |
| `.rodata` | 1,305,120 |
| `.data` | 57,188 |
| `.bss` | 455,808 |

`TEXT_END=0x38000` fits with 36,948 bytes spare. Symbols: `__heap_start=0x801f4870`,
`__heap_end=0x801f8330`, `__stack_top=0x801fb330`.

The E1M5 pruned WAD is unchanged: 1,204,400 bytes, sha256
`bc3eb1fd06c9b60918391bca27f58e14eab0bc7f483aece2be355e3d193794a0`.

## E1/E2 path neutrality

E1 embedded the build checkout path in two `__FILE__` strings (`r_data.c` and `w_wad.c`). The
current build maps the checkout root to a 75-byte neutral prefix, exactly the length of the original
build root, so the loaded layout is unchanged. E1 and E2 differ in 140 loaded bytes, all inside
those two strings. A read-instrumented `fastemu-lf` run from reset through frame 121 counted zero
loads overlapping either string (including their NUL bytes) in 38,400,713 instructions. E1 and E2
had identical cumulative instruction counts at every frame boundary, and all 120 frame dumps matched
the published oracle after encoding with the reference PNG encoder.

## Zone and RAM sizing

The exact-config diagnostic build was:

```sh
MAP=5 EVERY=2 RAM_SIZE=0x280000 ZONE=0x50000 \
  EXTRA_CFLAGS='-DQWEN_SCHEDULE_TABLE -DLF_ZONE_STATS' ./port-lf/build_fast.sh
```

Its fastemu run reached frame 121 with kills=1. The zone high-water line through frame 121 was:

- peak **282,248 bytes** (`0x44e88`)
- solid peak 279,468 bytes
- live solid about 271.5 KB at the end

I set `ZONE=0x46000` (286,720 bytes): measured peak plus **4,472 bytes** of headroom. This is a
small headroom deliberately; zone memory directly moves `__heap_start` up and therefore costs RAM.

RAM sizing exposed a second constraint beyond linking. The linker-only minimum was `0x1f8c80`,
but images that small fail in startup because picolibc's heap does not have enough room for WAD
lump metadata. Using the final objects and testing real fastemu execution to frame 121:

- `0x1f8000`: link fails (`writable RAM overflows into the stack`)
- `0x1fa000` and `0x1fb000`: link, but startup cannot allocate/reallocate WAD lump information
- `0x1fb330`: starts farther, then faults from heap exhaustion/corruption before frame 1
- `0x1fb340`: reaches frame 121, kills=1, no fault

So **`0x1fb340` is the smallest multiple-of-16 RAM_SIZE found that links, is accepted by
`lx.core`, and runs the required frame range**. The multiple-of-16 constraint keeps the initial
RISC-V stack pointer ABI-aligned. At this size the heap window is exactly 15,040 bytes; the
16-byte-smaller image fails, so heap headroom is effectively 0-15 bytes. This is intentional for
the minimum-size experiment, not a comfortable production margin.

The circuit acceptance check was stronger than constructing `core.Config`: `core.build` completed
and `core.snapshot` loaded the final ELF's initial machine state without error. Circuit numbers:

```text
ram_size=0x1fb340 text_end=0x38000
layers=23 dims=3572 heads=258 ffn_units=36719 max_units=8102 max_heads=16
```

For comparison, `0x1fc000` and `0x200000` are also 23 layers. `0x1fc000` would add 3,264 bytes of
heap slack at no layer cost, but it is not the smallest valid RAM size and was therefore not chosen.

## fastemu verification

Command shape:

```sh
./build/fastemu-lf ../guestprof/doom-e1m5-every2.elf \
  --res 160x100 --wad build/doom1.wad \
  --fbp-sym DG_ScreenBuffer --fc-sym qwen_frame_count \
  --frames 121 --trace ../guestprof/e1m5-every2-work/fast.trace \
  --dump-every 1 --dump-from 1 --dump-to 121 \
  --dump-dir ../guestprof/e1m5-every2-work/fastdump \
  --guest-out ../guestprof/e1m5-every2-work/fast.guestout
```

Result:

```text
steps=38400713 frames=121 halted=0 fault=-
```

Frame 121 trace row:

```text
121 210 -87.048 -47.971 0.000 19.69 94 1 91 12303.28 60 11 4294967295 4294967295 0 5 1 15.5 -5.7
```

Columns are the fastemu trace columns; the important fields are leveltime 210, health 94,
kills **1**, total killable things 91, map field 5.

## 1/1 fast-vs-REF comparison

Reference build:

```sh
REF=1 MAP=5 EVERY=2 EXTRA_CFLAGS='-DQWEN_SCHEDULE_TABLE' ./port-lf/build_fast.sh
cp build/doom-lf-ref.elf ../guestprof/e1m5-every2-work/doom-e1m5-every2-ref.elf
```

Reference ELF:

- size 4,833,220 bytes
- sha256 `c469280103aaf584288090c73ddf8e563f90572bde232d7327e3c16c9b5d1372`
- full WAD, C renderer, `-Os`, large reference RAM (`0x600000`)

Both fast and REF were run in fastemu with dumps of every frame 1..121. Results:

- compared 121/121 frames
- differing frames: **0**
- total compared PPM bytes: 5,809,815
- frame 121 sha256, both builds: `1827d311de03a2dcae46238849beedb42c568001ebe531b2718e3767c4bfaaf0`
- traces are byte-identical, sha256 `ad30fe5d5796e3ba4e773dd11ab4da30d47909e2a190b197b516e642920b9162`

This validates the fast render path against the same patched tree's C reference. It is not a
validation against unmodified upstream DoomGeneric.

## Unmodified vanilla DoomGeneric check

I did not produce a meaningful native unmodified-vanilla comparison. The blocker is concrete, not
effort: upstream commit `e257a09527062bfb986b6e5e0780839b6cbd5b71` hardcodes the renderer to
`SCREENWIDTH 320` and `SCREENHEIGHT 200` in `i_video.h`. One of the LF patch hunks is exactly what
makes those compile-time `DG_SCREENWIDTH`/`DG_SCREENHEIGHT` values. Without applying that hunk (or
editing the same lines by hand), a native x86 build cannot render the requested 160x100 internal
framebuffer at all. Running at 320x200 and cropping/scaling would not be a byte-for-byte 160x100
comparison.

There are further source-level semantic differences that a harness cannot reproduce without
editing upstream: `LF_EVERY` skips rendering but not simulation; `LF_NO_WIPE` removes wipe frames;
and the patch forces detail/screenblocks after config loading. A host-side harness can imitate
timing and keys, but cannot undo those upstream rendering differences.

Patch hunks that can change logic or pixels, and why:

- `d_main.c`: `LF_EVERY` changes which tics produce frames; `LF_NO_WIPE` removes all wipe-transition
  pixels and the time spent in the wipe loop; forced detail/screenblocks alter the renderer output;
  `SCREENHEIGHT` replacements change fullscreen/status-bar decisions away from hardcoded 200.
- `i_video.h`: makes the internal screen size configurable. This is the hard blocker for a 160x100
  vanilla build because upstream is fixed at 320x200.
- `i_video.c`: zeroing `I_VideoBuffer` removes allocator-history-dependent fuzz/edge pixels;
  `DG_SCREEN_IS_VIDEOBUFFER` removes the final blit (intended pixel-neutral, but changes memory use).
- `m_menu.c`: compile-time detail level and screenblocks directly change pixel doubling and viewport size.
- `m_fixed.c/.h`: fixed-point multiply/divide replacements are intended arithmetic-identical, but a
  range mistake would directly change renderer/gameplay results.
- `r_draw.c/.h`: rewritten low-detail column/span loops and optional assembly loops write the same
  intended bytes with wider stores; they are the largest pixel-equivalence risk.
- `r_plane.c/.h`: reduced `MAXVISPLANES`/openings can overflow on complex scenes; pre-shaded flat
  caching and direct span paths are intended exact but affect every floor/ceiling pixel if wrong.
- `r_segs.c`: per-segment texture-column caching and assembly column dispatch affect wall pixels if
  a cache key or clipping case is wrong.
- `r_things.c`: silent empty sprite definitions, optimized sprite lookup, and masked-column assembly
  dispatch can change sprite/weapon pixels or hide pruning mistakes.
- `st_stuff.c`: `LF_NO_STBAR` intentionally removes status-bar pixels.
- `doomdef.h`: disabling `RANGECHECK` changes invalid-input behavior from checked/errors to unchecked drawing.
- `doomgeneric.c`, `d_net.c`, `net_defs.h`, `statdump.c`: mostly memory/startup reductions; they are
  pixel-neutral only for the single-player no-demo path used here.
- `s_sound.c`: `LF_NO_MUSIC` changes sound selection only; no framebuffer effect.
- `tables.c/.h`: `SlopeDiv` inlining is intended arithmetic-equivalent.
- `w_wad.c/.h`: memory-mapped WAD directory/hash changes are intended lookup-equivalent, but pruning
  plus lookup mistakes can alter visible sprites/textures.
- `r_data.c/.h`, `r_main.c`, `r_state.h`, `z_zone.c`: exposure/localization/table-type and
  instrumentation changes are intended semantic-neutral when their stated invariants hold.

## Exact lx.ref tokens and PNGs

Command:

```sh
python3 \
  port-lf/lx_profile.py ../guestprof/doom-e1m5-every2.elf \
  --from 0 --to 121 --width 160 --height 100 --scale 2 \
  --png-dir ../guestprof/e1m5-every2 --wad build/doom1.wad \
  --csv ../guestprof/e1m5-every2-work/lx-profile.csv
```

Results:

- frame 1 (boot): **4,538,960 instructions, 6,732,595 tokens**
- frames 2..121 token sum: **49,752,167**
- frames 1..121 total: **39,128,373 instructions, 56,484,762 tokens**
- average over the 121 frame intervals: 323,375.0 instructions/frame, 466,816.2 tokens/frame
- max frame in 2..121: **638,152 tokens at frame 91**
- max overall: frame 1/boot, 6,732,595 tokens
- PNGs written: 121 files, scale 2, in `../guestprof/e1m5-every2/`

Component attribution from the profiler's selected interval:

| component | tokens/frame |
|---|---:|
| Floor/Ceiling (Spans & Planes) | 145,864.6 |
| Gameplay / Physics / AI | 108,292.0 |
| Other (WAD/HUD/Misc) | 90,566.0 |
| Walls (Columns) | 37,350.5 |
| Walls (Segs & Projection) | 36,576.3 |
| Sprites & Weapon | 17,453.1 |
| Fixed-Point Math / Div | 17,043.3 |
| BSP & Visibility | 13,670.5 |

## Emit and packed weights

`port-asm/emit_small.py` reads `__lx_ram_size` and `__lx_text_end` from the ELF, overrides
`RAM_SIZE`/`TEXT_END` in `run_kaggle.py`, and calls the stock CPU emit path:

```sh
mkdir -p /tmp/doom-e1m5-emit-data /tmp/doom-e1m5-emit-work
python3 port-asm/emit_small.py ../guestprof/doom-e1m5-every2.elf \
  --lxsrc ../../lxsrc \
  --data /tmp/doom-e1m5-emit-data \
  --work /tmp/doom-e1m5-emit-work
```

The circuit banner is 23 layers, 3,572 dims, hidden 3840. The published run's weights were
emitted on 8 CPU cores in 286 s. The output is 4,244,154,585 bytes (3.95 GiB) with sha256
`025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712`. Use a CPU box with at least
16 GB RAM and 10 GB free disk.

## Artifacts

- final ELF: `../guestprof/doom-e1m5-every2.elf`
- PNG frames: `../guestprof/e1m5-every2/frame-0001.png` .. `frame-0121.png`
- work artifacts (traces, dumps, REF ELF, logs): `../guestprof/e1m5-every2-work/`
