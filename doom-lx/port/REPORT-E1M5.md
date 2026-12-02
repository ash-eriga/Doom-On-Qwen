# E1M5 guest report — blocked by fixed LX memory size

## Result

The E1M5 fast guest cannot be built into the existing circuit memory image without changing
`RAM_SIZE` or `TEXT_END`. I stopped at that constraint as instructed. There is therefore no valid
final `doom-e1m5.elf`, no valid 1/1 frame comparison, no PNG set, and no final token measurement.
The measurements below are exact measurements of the pruned WAD and of oversized diagnostic builds;
they are not evidence that a final in-image guest exists.

Two independent memory failures exist:

1. With the current `ZONE=0x34000`, the link of the E1M5 fast ELF overflows the RAM region by
   **206,960 bytes** before gameplay even starts.
2. That zone is itself too small. Through frame 121 the measured E1M5 zone peak is **306,504
   bytes** (`0x4ad48`; solid peak 287,904, `0x464a0`). The configured zone is 212,992 bytes, short
   by **93,512 bytes**.

Using the same program/WAD and rounding the zone up to 307,200 bytes (`0x4b000`, the first
4 KiB-like round value above the measured peak), the estimated minimum guest RAM is
**2,088,224 bytes** (`0x1fdd20`). Rounded up to the circuit's 8 KiB RAM granularity it is
**2,088,960 bytes** (`0x1fe000`). The fixed value is 1,769,472 bytes (`0x1b0000`), so the shortfall
is **318,752 bytes unrounded** or **319,488 bytes** after granularity rounding. `TEXT_END=0x38000`
does fit: `.text` is 192,704 bytes, leaving 36,672 bytes unused.

## Commits

Branch `e1m5`, no pushes:

- `1df289a port-lf: generalize WAD pruning by map`

## WAD pruning

Commands run:

```sh
python3 port-lf/prune_wad.py \
  --out /tmp/e1m5work/e1m1-after2.wad --stats
python3 port-lf/prune_wad.py --map E1M5 \
  --out build/e1m5-pruned.wad --stats
```

Results:

- default E1M1 output is byte-identical to the pre-change WAD:
  `ce6c2a5b05347e2849b1c2df9260bde0286731bf12918a0b3776802832a86558`, 944,664 bytes
- E1M5 pruned WAD: `build/e1m5-pruned.wad`, **1,204,400 bytes**, 525 lumps, sha256
  `bc3eb1fd06c9b60918391bca27f58e14eab0bc7f483aece2be355e3d193794a0`
- E1M5 prune composition: map 89,313 B; patches 385,056 B (83 lumps, 40 real textures,
  35 stubbed); sprites 563,124 B (326 lumps); flats 126,976 B (31 lumps); HUD 7,252 B (63 lumps)
- All nine episode-1 maps prune without a script error. This was a parser/generator smoke test,
  not a memory-feasibility claim.

The generalized pruner derives the map marker/lumps, sidedef textures, sector flats, THINGS,
player-corpse frames, weapon pickups, and conditional monster projectile/effect families from the
selected map and DoomGeneric's state/mobj tables. E1M1 deliberately keeps a legacy compatibility
path for its original shifted weapon-table parse and mistaken legacy weapon keys; that is the only
way to satisfy the hard requirement that the default E1M1 WAD remain byte-identical. The corrected
weapon pickup table and weapon state indexing are used for other maps. E1M5 contains no dead-player
THINGS, so its WAD contains no `PLAY*` marine-body sprite frames at all.

## Build facts

Exact failing final-build command:

```sh
export PATH="$RISCV_TOOLCHAIN/bin:$PATH"
export PICO="$RISCV_PICOLIBC"
MAP=5 PRUNE=1 EXTRA_CFLAGS=-DQWEN_SCHEDULE_TABLE ./port-lf/build_fast.sh
```

Linker failure:

```text
section `.bss' will not fit in region `RAM'
writable RAM overflows into the stack
region `RAM' overflowed by 206960 bytes
```

Diagnostic link with unchanged `TEXT_END=0x38000` and the current zone size but oversized RAM
(`RAM_SIZE=0x240000`) produced these section sizes:

| section | bytes |
|---|---:|
| `.text` | 192,704 |
| `.rodata` | 1,305,200 |
| `.data` | 57,188 |
| `.bss` with `ZONE=0x34000` | 382,152 |

The zone measurement build used:

```sh
MAP=5 RAM_SIZE=0x280000 ZONE=0x50000 \
EXTRA_CFLAGS='-DQWEN_SCHEDULE_TABLE -DLF_ZONE_STATS' ./port-lf/build_fast.sh
```

With `ZONE=0x50000`, `.bss` was 496,840 bytes. `fastemu-lf` then reached frame 121 in
34,955,371 instructions (0.20 s, no machine fault). The first attempt with `ZONE=0x34000` did not
reach frame 1: the guest stopped in startup with `Z_Malloc: failed on allocation of 4228 bytes`.

## Diagnostic gameplay facts

These are from the oversized `ZONE=0x50000` measurement build using `fastemu-lf --trace`; they are
useful facts about the schedule, but not measurements of a valid final-memory guest:

- frame count reached: 121; map field stayed 5
- player health: 100 at frame 1, 90 at frame 121 (range 90..100)
- kills: **0** at every frame, of 91 total killable things
- nearest-enemy health never changed: 30 at every frame; nearest type field stayed 2
- no enemy-health transition was recorded, so there is no evidence of a hit or kill
- fire bit was present at frames 87, 101, 102, 103, and 120
- nearest-enemy squared-distance metric decreased from 365,923.71 at frame 1 to 39,147.79 at
  frame 121
- player position moved from (-224.000, -623.219), angle 90.00°, at frame 1 to
  (-143.313, -224.118), angle 53.09°, at frame 121

## Patch audit

`port-lf/doomgeneric-lf.patch` is applied to the shared `doomgeneric/doomgeneric` source tree.
A `REF=1` build compiles that same patched tree, so **the reference is not unmodified vanilla
DoomGeneric**. It disables the fast-build-only assembly/fixed-point/status-bar macros and uses the
full WAD, larger RAM, and `-Os`, but the patch's unconditional or separately enabled parts are still
present. Thus the intended 1/1 test would validate fast-vs-reference equivalence, not vanilla-vs-port
equivalence.

Hunks that can affect pixels, game-visible behavior, or failure behavior:

- `d_main.c`: `LF_NO_WIPE` removes wipe-transition pixels; `LF_EVERY` would skip rendered frames
  when greater than 1 (inactive at 1); compile-time detail level/screenblocks intentionally change
  the rendered image; use of `SCREENHEIGHT` rather than 200 changes status-bar/fullscreen decisions
  at nonstandard resolutions.
- `i_video.c`: zeroing the framebuffer makes initial/fuzz-source bytes deterministic and can alter
  pixels versus allocator-history-dependent memory; `DG_SCREEN_IS_VIDEOBUFFER` skips a copy but is
  intended to be pixel-identical.
- `m_fixed.c`/`m_fixed.h`: the 32-bit `FixedDiv` fast path and inline multiply are intended to be
  arithmetic-identical; the division shortcut is a proof obligation on operand range and is therefore
  a pixel-risk hunk if that assumption is wrong.
- `m_menu.c`: compile-time detail level and screenblocks directly alter rendering.
- `doomdef.h`: disabling `RANGECHECK` changes invalid-input behavior from `I_Error`/checks to
  unchecked drawing; valid input is intended to be unchanged.
- `r_draw.c`/`r_draw.h`: the rewritten low-detail C loops and optional assembly column/span loops are
  the main pixel-equivalence risks. Halfword stores are intended to write the same two bytes; the
  patch itself documents an earlier unexplained low-detail span mismatch, while `build_fast.sh` now
  enables assembly loops it says were validated as exact on earlier E1M1 frames.
- `r_plane.c`/`r_plane.h`: smaller `MAXVISPLANES`/`MAXOPENINGS` can turn complex valid scenes into
  overflow/errors; the pre-shaded flat cache and direct assembly span paths are intended pixel-exact
  but depend on the correctness of their keying and replacement logic.
- `r_segs.c`: per-segment column caching and direct assembly column calls are intended to perform the
  same lookups/pixels, but a cache-key mistake would be pixel-visible.
- `r_things.c`: empty sprite definitions now return silently instead of erroring; this is only
  pixel-neutral if pruning never drops a visible sprite/frame. The optimized sprite lookup compares
  the low 32 bits of the name key, equivalent to the original four-character prefix comparison.
  Masked-column assembly dispatch is another pixel-equivalence risk.
- `s_sound.c`: `LF_NO_MUSIC` suppresses music selection/lookup; no framebuffer effect.
- `st_stuff.c`: `LF_NO_STBAR` intentionally removes the status bar; at screenblocks 11 that is the
  intended fullscreen configuration but it is not vanilla default output.
- `tables.c`/`tables.h`: `SlopeDiv` was moved inline with the same expression; intended arithmetic
  equivalence.

Hunks judged memory-layout or instruction-count only when their stated invariants hold:
`doomgeneric.c` no-screen-malloc, `d_net.c` checksum bypass, `net_defs.h`/`statdump.c` smaller
single-player buffers, `r_data.c/.h` composite-column exposure, `r_main.c` table type/boot scan,
`r_plane.c` inlining/localization, most of `r_segs.c` localization, `r_things.c` boot lookup
bucketing, `w_wad.c/.h` memory-mapped directory and hash keys, and `z_zone.c` instrumentation
(compiled only with `LF_ZONE_STATS`).

## Not reached because of the memory blocker

- final in-image `MAP=5` ELF and its sha256
- zone-headroom confirmation under `RAM_SIZE=0x1b0000`
- `REF=1` build and byte-for-byte frame comparison
- final PNG frames and `guestprof/doom-e1m5.elf`
- final lx.ref token counts
