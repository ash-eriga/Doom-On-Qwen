# Qwen on Doom: teaser (new edit)

`out/qwen-on-doom.mp4`: 21.6 s, 1920×1080, 30 fps (649 frames), H.264 High 4.2 yuv420p BT.709 +
AAC 48 kHz stereo, −14 LUFS. Made for X/Twitter (under 512 MB and 2:20, 16:9, faststart).
`out/contact-sheet.png`: 30 frames of the encoded file, one every 29 frames (~0.97 s), stamped with time and frame.

Everything is built locally from this repo: the 120 run frames (`../run/frames-final/`), the token
counts (`../reference/frame-tokens.csv`), the network's per-layer map
(`../reference/net-structure/scene-e1m5.json`), and code. No samples, footage, cloud services or paid APIs.

## Rebuild

```bash
cd video
./build.sh
```

`build.sh` runs `npm ci` if `node_modules/` is missing, then:

| step | command | output |
|---|---|---|
| picture | `node render.mjs` | `build/frames/f0000.png … f0648.png`, `build/render-log.json` (~8 min on a GTX 1060; all of `./build.sh` ~14 min) |
| sound | `node audio.mjs` | `build/audio.wav` (2 s) |
| encode | `./encode.sh` | `out/qwen-on-doom.mp4` (two-pass loudnorm, x264 single-thread) |
| sheet | `./tools/contact-sheet.sh` | `out/contact-sheet.png` |
| checks | `node tools/verify.mjs` | exits non-zero on any failure (see "Checks") |

Requirements: Node ≥ 20, ffmpeg with libx264, and Playwright's headless Chromium:
`npx playwright-core install chromium-headless-shell`. On this machine that installer downloaded the
zip and then hung while unpacking it. The fix was to unpack the same zip by hand into
`~/.cache/ms-playwright/chromium_headless_shell-1194/` and `touch INSTALLATION_COMPLETE` there.
Rendering uses the real GPU through ANGLE/Vulkan when it is available.

Partial re-renders: `node render.mjs --from 500 --to 640` or `--only 0,240,588`. Frames depend only on
their frame number, so a partial render matches the full one.

Determinism: the picture and sound use no clock and no `Math.random` (the clock only times the render log). Geometry comes from a seeded PRNG and all animation is a
function of the frame number. Audio uses a seeded PRNG. `build/`, `out/` and `node_modules/` are gitignored.

## How it is put together

```
src/timeline.mjs   every time in the film: gameplay hold schedule, captions, camera keys, cues (shared by picture + sound)
src/scene.mjs      three.js opener: the 23 layers built from scene-e1m5.json, the token loop, the framebuffer's heads, its bytes, the screen
src/hud.mjs        2D layer: letterbox, captions, the screen's brackets + byte readout, token HUD (and its build-in), title slam, slow-motion tag, gib wipe, end card
src/main.mjs       compositor: sub-frames (180° shutter; 12 in the opener, which also sample the lens, 6 after) averaged in a float buffer; final grade pass
src/index.html     fonts (Archivo variable, JetBrains Mono, Press Start 2P, all from npm) + import map
render.mjs         local static server + headless Chromium -> PNG frames
audio.mjs          procedural score (drone, pulse, bass, risers, impacts, reverb), cues from the timeline
```

**Gameplay pixels.** The compositor picks the game frame from the integer output frame. It never uses a
sub-frame for this, so two game frames are never blended. It reads the 320×200 PNG with `texelFetch`
(nearest) and writes it with weight 1. In the normal 9× window (1440×900 at 240,90) every output pixel is
the source pixel. The exception is a stylistic scanline: rows 7–8 of each 9-pixel row are ×0.8. Grain,
vignette, chromatic aberration and the bias-light glow only touch pixels outside the picture.
The HUD is clipped out of the picture rect, so its text glows cannot tint it. Overlays on top of the
picture appear only in three places: the "IT RUNS DOOM." scrim over frames 2–4, the counter during the
full-bleed slow motion, and the gib wipe at the headshot. During the slow-motion push in, the
enlarged picture carries the camera move's motion blur. That blur averages one game frame at slightly
different scales, never two frames.

## Timeline (30 fps)

| time | frames | what |
|---|---|---|
| 0.0–2.4 s | 0–71 | **Shot 1, inside.** 2.39:1 letterbox. From behind the input, down the stack: one token leaves the input and flies along the residual axis through L00–L11, lighting each layer it passes; focus follows it; the camera cranes out to the side. Captions: "THIS IS A NEURAL NETWORK." → "NOBODY TRAINED IT." |
| 2.4–5.8 s | 72–173 | **Shot 2, the machine.** Hard cut to the whole network side-on. A token makes one pass (1.5 s); as it passes each part, a callout names it (FETCH, DECODE, REGISTERS, ALU, MEMORY, OUTPUT, with layer and count). Then the output goes back over the top into the input and the loop speeds up, each closing a thump. Captions: "ITS WEIGHTS ARE A RISC-V CPU." → "ONE TOKEN AT A TIME." |
| 5.8–7.2 s | 174–215 | **Into layer 20, no cut.** The same shot flies on: the camera leaves the wide view with the wide view's own velocity, swoops down to the stack and along it, past the bare rings of L14–L19, and comes round to the front of layer 20. The rest of the network goes dark as it arrives, the letterbox opens, and the framebuffer's 3 RAM heads light up. Caption: "ITS MEMORY HOLDS THE SCREEN." (6.3–7.6 s) |
| 7.2–8.8 s | 216–263 | **The screen is assembled from memory.** An empty screen hangs above the ring, with the gameplay HUD's amber brackets on its corners. The 16,000 framebuffer bytes leave the 3 heads in address order (ram246 first, then ram247, then ram248), each a dot in the colour of the frame-2 pixel it holds, and land on that pixel: frame 2 builds row by row from the top, each pixel flashing as it lands. A readout above the screen counts the bytes on screen (0 → 16,000) and shows the address of the last one (0x801ECEF8 → 0x801F0D77). From 8.3 s the camera pushes into the screen |
| 9.0 s | 270 | **Slam**: "IT RUNS / DOOM." slams in with an impact and a shake while the camera settles |
| 9.1 s | 273 | **Lock**: the 3D screen lands exactly on the 9× window (its brackets on the HUD's) and dissolves (6 frames) into the crisp game layer. Frame 2 is held 10 frames under the title |
| 9.4–16.2 s | 283–484 | **Gameplay at 15 fps**: frames 3–103, 2 output frames each (0.86× real game speed: the run renders a frame every 2 game tics, 35 tics/s, i.e. 17.5 fps). The title leaves over frames 3–4 while the HUD builds in: the top strip wipes in from the window's corners (9.2–9.5 s), the tokens-per-frame bars sweep in left to right (9.4–10.0 s). HUD: tokens since frame 1, frame n/121, a tokens-per-frame bar per frame. Captions in the bottom strip: sequential/model-alone, byte-for-byte check. Sound: 120 bpm pulse and bass, plus a data-tick texture whose density follows tokens per frame. The sergeant's shots (77, 80) and the pistol (91) get hits |
| 16.2–17.4 s | 485–520 | **Slow motion**, labelled "SLOW MOTION · FRAMES HELD LONGER · NONE ADDED". Frames 104–108 held 8/14/10/10/14 output frames. The picture pushes to full bleed (≈13×, nearest) on the sergeant. At frame 105 (the headshot, kill per `fast.trace`) there is a punch-in, a shake and the slowed shotgun boom |
| 16.6 s | 499 | **Gib wipe, on the headshot**: 6 output frames after frame 105 lands, pixel blood bursts from the sergeant and floods the screen while his head comes apart (106–108). Frames 109–121 are not shown: they would be under the blood |
| 17.4–21.6 s | 521–648 | **End card**: the blood drains column by column and leaves a dripping pixel "DOOM", then four lines of copy. Low chord, drop "plinks" timed to the drips |

Everything from the gameplay on is the previous edit's, 10 frames later (the transition is 43 frames longer, the frame-2 hold under the title 23 frames shorter).

## Claims, and where each comes from

Every on-screen number is read at render time from `reference/frame-tokens.csv` or
`reference/net-structure/scene-e1m5.json`, or is a fact in `HANDOFF.md`. The opener's callouts and
caption numbers are not typed in: `src/scene.mjs` (`#labelSpecs`, `values()`) computes them from the
JSON, which `reference/net-structure/extract_scene.py` built from the lx circuit and checked against
this run's `packed.pt` (head and unit counts per layer equal; all 36,719 units in the same order). The old edit's figures ("Qwen3.5-4B", 55 layers, 106.1M tokens, 192×120) appear nowhere.

| on screen | source |
|---|---|
| "THIS IS A NEURAL NETWORK." | HANDOFF "Facts": the machine is a Qwen3.5-architecture model (`Qwen3_5ForCausalLM`), a transformer; it runs as one |
| "QWEN3.5 ARCHITECTURE · 23 LAYERS" | HANDOFF "Facts": 23-layer Qwen3.5-architecture model (`Qwen3_5ForCausalLM`). JSON `stats.layers` = 23 = `len(packed.pt["mlp"])` |
| "NOBODY TRAINED IT." / "WEIGHTS COMPILED, NOT LEARNED" | Facts: "weights compiled, not trained". "The run": "compiled into `Qwen3_5ForCausalLM` weights — no training" |
| "ITS WEIGHTS ARE A RISC-V CPU." | "The run": linuxformer LX machine (RV32IM) compiled into the weights. The guest is an RV32IM DoomGeneric ELF |
| "258 HEADS · 36,719 MLP UNITS" | JSON `stats.heads`, `stats.ffn_units` (lx `core.stats()`); per layer equal to `packed.pt` `gdn[L].kh` rows and `mlp[L].w_g` rows (asserted by `extract_scene.py`) |
| "FETCH · L02 · 4 ROM HEADS" | JSON `rom`: 4 heads `rom0`–`rom3`, all in layer 2; they hold the kernel text (`text_end` 0x38000 = 229,376 B) |
| "DECODE · L03 · 3,174 UNITS" | JSON `layers[3].unit_groups.decode` (lx nodes `op`, `uop`, `rd==`, `rs`, `imm`, …); the layer with the most decode units |
| "REGISTERS · L04 · 2 HEADS" | JSON `layers[4].head_groups.regs`: heads `regs.rs1`, `regs.rs2` (the register file's two read ports) |
| "ALU · L04–L09 · 26,798 UNITS" | JSON: sum of `unit_groups.alu` over all layers; nonzero only in L04–L09 |
| "MEMORY · L07–L21 · 226 RAM HEADS" | JSON `ram`: 226 heads `ram28`–`ram253` in layers 7–21, 8 KiB of guest RAM each (the last one 4,928 B), 0x80038000–0x801FB340 |
| "OUTPUT · L22 · 1,390 UNITS" | JSON `layers[22].unit_groups.output` (lx `exit` nodes: the output code, i.e. the next token). Layer 13 has 123 more `exit` units; they are drawn red too, but not labelled |
| "EACH OUTPUT IS THE NEXT INPUT" / "ONE TOKEN AT A TIME." | Facts bullet 1: sequential, every token the model's own argmax, fed back |
| "FRAMEBUFFER BYTES ON SCREEN 7,374 / 16,000" | JSON `framebuffer.bytes` = 16,000 (160×100, 8-bit). The running count is the number of bytes the animation has landed on the screen by that frame (`bytesLanded` in `src/timeline.mjs`, the same formula the screen's shader uses). It stops at 16,000 |
| "ADDRESS 0x801EEBC5" | the address of the last byte landed: JSON `framebuffer.addr` (0x801ECEF8) + count − 1; it ends at 0x801F0D77, the framebuffer's last byte |
| "FRAMEBUFFER · 16,000 BYTES · 3 HEADS OF LAYER 20" / "ITS MEMORY HOLDS THE SCREEN." | JSON `framebuffer`: 160×100 8-bit at 0x801ECEF8 (`I_VideoBuffer` at frame 2, read from the reference machine by `find_fb.py`). Those bytes lie in RAM heads `ram246` (4,360 B), `ram247` (8,192 B), `ram248` (3,448 B), head slots 11–13 of layer 20 |
| "SEQUENTIAL · MODEL-ALONE" / "EVERY TOKEN IS THE MODEL'S OWN OUTPUT, FED BACK IN." | Facts bullet 1. HANDOFF intro: every token was the model's own argmax, fed back, no teacher forcing |
| "ALL 120 FRAMES MATCH THE CPU REFERENCE, BYTE FOR BYTE." / "BYTE-IDENTICAL TO THE CPU REFERENCE" | Facts bullet 5. Result line `frames_compared=120 frames_differ=[]` |
| "TOKENS SINCE FRAME 1" counter | `tokens_since_frame1` of the frame on screen. It changes only when a new frame lands and never interpolates. The boot was injected at frame 1, hence "since frame 1" |
| tokens-per-frame bars and number, "MAX 638,152 (FRAME 91)" | `tokens_since_frame1[f] − tokens_since_frame1[f−1]`. The maximum is computed from the CSV and matches Facts bullet 3 |
| "FRAME 042 / 121" | the index of the PNG on screen (frames 2–108 are shown; the run has 2–121) |
| "SLOW MOTION · FRAMES HELD LONGER · NONE ADDED" | `SCHEDULE` in `src/timeline.mjs`. `verify.mjs` checks order and coverage |
| "RAN INSIDE A 23-LAYER QWEN3.5 MODEL" | Facts bullet 4 |
| "49,752,167 TOKENS · SEQUENTIAL · EACH ONE ITS OWN OUTPUT" | CSV `tokens_since_frame1` at frame 121 = 49,752,167, the "49.75M tokens for frames 2..121" in Facts. The run's total of 49,800,000 includes tokens past frame 121, so the video uses the exact frames-2–121 figure |
| "E1M5 · 120 FRAMES" | Facts |
| `github.com/ash-eriga/Doom-On-Qwen` | Carried over from the original edit's end card. **Unverified** for this run: the E1M5 weights, ELF and branch are not published yet (see HANDOFF) |

### Opener: what is data and what is drawn

Data (from `scene-e1m5.json`):

- 23 layers in order along the axis. Each layer's ring has 16 slots, the host's 16 key heads per layer.
  A slot is lit when the layer has a head there. Head *i* of a layer sits in slot *i*, in the order
  `lx.emit` writes them. Its colour is its function group (state, fetch, decode, registers, ALU,
  control, memory, output; by lx node name, see `GROUPS` in `extract_scene.py`).
- Each layer's disc has one dot per MLP unit (36,719 in all), in the layer's unit order from the centre
  out. A dot's colour is its unit's group; its brightness is its fan-in (nonzeros of its gate and up
  rows in `packed.pt`). The disc's area is proportional to the unit count: L05 (8,102 units) is the
  largest, L14–L20 have none, so they are bare rings.
- Layer 20: the framebuffer's 3 heads are the real ones (L20, slots 11–13; `ram246`, `ram247`,
  `ram248`). `src/scene.mjs` checks that their address ranges cover the framebuffer exactly
  (4,360 + 8,192 + 3,448 = 16,000 bytes, contiguous). Each byte leaves the head that holds it, from a
  small nozzle laid out as lx stores RAM in a head (word *w* → value head *w* & 7, byte *a* & 3).
  Bytes leave in address order. Byte offset *o* is frame-2 pixel (*o* mod 160, ⌊*o*/160⌋), so the
  screen fills row by row from the top: ram246 holds rows 0–27, ram247 rows 27–78, ram248 rows 78–99.
  A byte's colour is the frame-2 pixel it holds.
- The screen is the run's frame 2, drawn so that at the lock it equals the gameplay layer: same
  `texelFetch`, same scanlines, colours put through the inverse of the compositor's ACES tone curve.
  A pixel shows once its byte has landed and is at its exact value 0.16 s after that. The last byte
  lands at 8.62 s, so the screen is exact from 8.78 s; the lock is at 9.1 s.
- The readout above the screen: the byte count and the address are computed from the JSON's
  `framebuffer.addr` and `bytes` (see the claims table).

Drawn, not data:

- The ring and disc shapes, their spacing, the colours, and the feedback arc's path.
- The token's speed. The run averaged ~415,000 tokens per game frame (49,752,167 over 120 frames).
  Shot 1 shows one token crossing in ~4 s; shot 2 speeds up to ~14 loops per second.
- The layer flash when the token passes. It marks the token's position, not real activations.
- The bytes' flight: its path, its timing (launches spread over 1.15 s, 0.32 s each), the dots'
  size, the white-hot start, the lifted saturation in flight and the landing flash. It shows which
  byte becomes which pixel. The machine does not move bytes anywhere, and it does not write the
  framebuffer in this order or at this speed.
- The screen's place (above the ring, in front of it), its glass and its brackets. The brackets are the
  gameplay HUD's, projected onto the 3D screen's corners; at the lock they coincide with the HUD's.
- The camera's flight from the wide shot to layer 20.
- Floor reflection, dust, bloom, depth of field, motion blur, and all sound. The run produced no audio.

`src/tower.mjs` (the old opener: 23 decorative plates, only the count was data) is gone.

## Checks (`node tools/verify.mjs`)

1. The container is H.264 High, 1920×1080, yuv420p, 30/1 fps, exactly 649 decoded frames, 21.633 s
   (video, audio and container), and AAC 48 kHz stereo under 512 MB. The decoded audio peaks at
   ≤ −0.5 dBFS. ffmpeg's AAC encoder with TNS on had added a +3.5 dBFS click at 1.3 s, so
   `encode.sh` turns TNS off.
2. Across the render log the game frame never goes backwards, stays within 2–108 (`TL.LAST_SHOWN`), and
   every one of those 107 frames appears.
3. On every "pure" frame (game at rest in the 9× window, no title, shake or wipe over it), each pixel
   of the 1440×900 window is compared with the source PNG. That is 184 frames and 238M pixels, and every game frame shown wholly between the title fade and the slow-motion push-in (7–98) must be among them. The title is gone at `TITLE.end + 1`, so frames count as pure from `TITLE.end + 2` (the margin was +6). Game frame 6 now sits under the title's fade-out, because the title moved to overlap the first gameplay frames.
   Non-scanline rows must be exact. Scanline rows must be round(0.8·src) ±1. The check runs on the
   rendered PNGs. The H.264 encode is lossy (CRF 16, 4:2:0), as every upload to X is.

Determinism, re-tested on 2026-12-02 after the transition rework: a partial render (frames 0, 180, 200,
216, 230, 245, 262, 270, 273, 276, 285, 291, 400, 499, 600) matches the full render byte for byte, and
the render log is unchanged. Re-running `audio.mjs` gave the same WAV, and re-running `encode.sh` gave the
same mp4 (md5 `e189afd4…bc890bd25`). Earlier, before the retimes, two full renders gave 846 byte-identical PNGs. All of this
was on one machine (GTX 1060, ANGLE/Vulkan). Another GPU or driver may change 3D-layer pixels by a
level or so. It cannot change gameplay pixels, which pass through `texelFetch` untouched and are
checked by check 3.
