# Doom on Qwen

[![Teaser: Doom ran inside a 23-layer Qwen3.5 model. Click for the 1080p video with sound.](docs/teaser.webp)](https://github.com/ash-eriga/Doom-On-Qwen/releases/download/e1m5-run-v1/qwen-on-doom.mp4)

**[Watch in 1080p with sound](https://github.com/ash-eriga/Doom-On-Qwen/releases/download/e1m5-run-v1/qwen-on-doom.mp4)** · [Release assets](https://github.com/ash-eriga/Doom-On-Qwen/releases/tag/e1m5-run-v1) · [Reproduce it](#reproduce-it)

Doom E1M5 ran sequentially inside a 23-layer Qwen3.5-architecture model: every one of the
49.8 million generated tokens was the model's own argmax, fed back as the next input. All 120
generated frames match the CPU reference byte for byte.

The weights were not trained. They were emitted by a compiler from the linuxformer LX machine:
a RISC-V computer whose registers, RAM and program counter live in the model's recurrence state.
DoomGeneric runs on that machine as a real guest program. The model is not a video generator and
no part of the run samples or inpaints pixels; it executes the guest instruction stream one token
at a time.

## Result

The 120 frames the model generated, played back in order:

![Doom E1M5 generated inside a compiled Qwen3.5 machine](docs/preview-e1m5.webp)

| fact | value | source |
|---|---:|---|
| run date | 2026-12-02 | [`run/log-0.txt`](run/log-0.txt) |
| map | E1M5, shareware `doom1.wad`, unmodified gameplay | [engine build report](doom-lx/port/REPORT-E1M5-EVERY2.md) |
| input | fixed autopilot key schedule baked into the ELF | [`doom-lx/port/port-lf/qwen_schedule.inc`](doom-lx/port/port-lf/qwen_schedule.inc) |
| rendered frames | 120 (`frame-0002` … `frame-0121`) | [`run/frames-final/`](run/frames-final) |
| tokens, frames 2–121 | 49,752,167 | [`reference/frame-tokens.csv`](reference/frame-tokens.csv) |
| tokens generated in run | 49,800,000 | [`run/result-0.json`](run/result-0.json) |
| inputs checked | 49,800,000 / 49,800,000 | [`run/result-0.json`](run/result-0.json) |
| frame correctness | 120 compared, 0 differ | [`run/result-0.json`](run/result-0.json) |
| model architecture | `Qwen3_5ForCausalLM`, compiled weights | [`reference/net-structure/scene-e1m5.json`](reference/net-structure/scene-e1m5.json) |
| circuit shape | 23 layers, 3,572 dims, 258 heads, hidden 3,840 | run log, circuit banner |
| guest machine | linuxformer LX, **RV32IMA** | `lxsrc/lx/lx/spec.py` |
| guest ELF | path-neutral rebuild, sha256 `2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4` | build report |
| weights | 4,244,154,585 bytes; sha256 `025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712` | CPU emit |
| speed | 4,660.1 tokens/s kernel; 4,609.1 tokens/s wall | [`run/result-0.json`](run/result-0.json) |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 95 GiB | [`run/result-0.json`](run/result-0.json) |
| final GPU time | 10,804.7 s (about 3 h) | [`run/result-0.json`](run/result-0.json) |
| measured cost | about US$10.25 at the run's $0.000942/s GPU price | arithmetic from the log |
| framebuffer | 160×100 8-bit; PNGs are nearest-neighbor 320×200 | run configuration |

Boot was skipped: the machine state at frame 1 was computed on CPU and injected. That boot prefix
is 6,732,595 tokens. It is not part of the GPU-generated token count. The run target of 49.8M
tokens overshoots frame 121 slightly; the exact frames-2-through-121 total is 49,752,167.

## What “sequential / model-alone” means

At every step the model produces one token. The host writes that token back as the next input.
It does not supply a reference token, repair a wrong token, run a proposer model, or verify a
chunk and then roll the model forward. A CPU copy of the reference machine runs beside the model
only as an observer: it checks the token stream and is never read by the model.

The checker also verifies that every kernel input is either the model's previous output or an
explicitly typed byte. In this run there were no typed gameplay bytes because the key schedule is
inside the guest. `inputs_checked = tokens = 49,800,000` in the result JSON.

## How correctness is checked

1. `mega_check.py` compares the megakernel with the stock decode for 2,000 initial tokens.
2. The CPU reference machine checks every generated token beside the run.
3. At each frame boundary the framebuffer inside the model state is compared with the CPU
   reference's RAM. The result is `frames_compared=120`, `frames_differ=[]`.
4. The committed oracle hashes all 120 output PNGs:

   ```sh
   python oracle/check_frames.py run/frames-final
   # 120/120 frames match e1m5-frames.md5
   ```

   The oracle is a hash of exact PNG bytes in [`oracle/e1m5-frames.md5`](oracle/e1m5-frames.md5).
   `oracle/check_frames.py` exits nonzero unless all 120 files are present and identical.

### Frame 49 note

The raw GPU snapshot for frame 49 was taken a few thousand tokens after that frame completed and
already contained eight pixels of frame 50. Those pixels are correct frame-50 pixels, not a model
error. The committed `run/frames-final/frame-0049.png` is the completed frame reconstructed from
the exact reference boundary. Every committed frame is byte-identical to the CPU reference and
passes the oracle above.

## Reproduce it

The reproduction has no Modal dependency. It works on a local Linux machine or a notebook host
with an NVIDIA GPU. CPU-only machines can run the build, weight emit and reference-frame check.

You need:

- Linux, git, Python 3.11+
- shareware `doom1.wad` v1.9, MD5 `f0cefca49926d00903cf57551d901abe`
- only for `--build-elf`: a RISC-V bare-metal toolchain and picolibc (see below)
- about 16 GB RAM and 10 GB free disk for the CPU weight emit
- for the GPU stage, an NVIDIA driver >= 580 (CUDA 13) and the GPU listed under "GPU modes"

Install the pinned Python stack (the notebook does this for you):

```sh
pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cu130   # CPU-only: .../whl/cpu
pip install 'transformers==5.22.*' fla-core==0.5.2 flash-linear-attention==0.5.2 accelerate safetensors numpy pillow
pip install --no-deps torchcodec
# GPU modes only: nvcc matching torch's CUDA, used to compile the megakernel at run time
pip install 'nvidia-cuda-nvcc==13.0.*' 'nvidia-cuda-crt==13.0.*' 'nvidia-nvvm==13.0.*' 'nvidia-cuda-cccl==13.0.*' 'nvidia-cuda-runtime==13.0.*'
```

A public copy of the shareware WAD with the right MD5 is, for example,
`https://github.com/Akbar30Bill/DOOM_wads/raw/master/doom1.wad` (third-party mirror; check the MD5).

Then:

```sh
git clone https://github.com/ash-eriga/Doom-On-Qwen
cd Doom-On-Qwen
python reproduce.py --wad /path/to/doom1.wad --mode cpu
```

`reproduce.sh` is the shell entry point:

```sh
MODE=cpu WAD=/path/to/doom1.wad ./reproduce.sh
```

The CPU mode:

1. uses the engine in [`doom-lx/port`](doom-lx/port), part of this repository;
2. verifies the committed path-neutral E1M5 ELF against sha256 `2e5098dd…d0ef4`;
3. emits `packed.pt` on CPU and requires sha256 `025813c9…e4712`;
4. steps the LX reference machine to frame 2 and compares the PNG with the oracle.

The exact build command is documented in the [engine README](doom-lx/port/README.md). The published ELF is a path-neutral
rebuild (E2) in [`guest/doom-e1m5-every2.elf`](guest/doom-e1m5-every2.elf). The GPU run itself
executed the earlier artifact E1, sha256 `f8b1858481e158b36378c49a18ada0bdf25ff927ca6e73c51a0103062c9ff320`, with weights sha256 `025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712`.

E2, sha256 `2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4`, has the same entry point, program headers, alloc section layout and `.text` as
E1. Their loaded bytes differ only inside two fixed-width `__FILE__` strings in `.rodata`: 140
bytes total, in eight contiguous differing ranges. The exact ranges are emitted by
[`tools/compare_elf.py`](tools/compare_elf.py). An instrumented reference emulator ran both ELFs
from reset through frame 121. Each run executed 38,400,713 instructions, had identical cumulative
instruction counts at every frame boundary, and made **zero loads** overlapping either string or its
terminating NUL. All 120 frame dumps from both runs encode to `oracle/e1m5-frames.md5`.

The emitted weight file W2 is byte-identical to W1, so its sha256 is also `025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712`. This is expected:
`packed.pt` contains circuit weights, not the injected machine snapshot. Initial RAM is loaded by
the host when a session starts; because the differing bytes are never read, they cannot affect the
boot trace or any generated token. The tensor-by-tensor difference is therefore zero tensors and
zero rows.

Clean clones at two different checkout path lengths both build sha256 `2e5098dde743805e5b6d757bcfb9c77f351e1c9b1d171576d9141308733d0ef4`. Debug sections,
which did contain toolchain paths, are stripped from the shipped ELF; they are not loaded by the
machine. `reproduce.py --build-elf` rebuilds from source and requires the same sha256.

That sha256 needs the reference toolchain: `riscv64-unknown-elf` GCC 14.2.0 (Debian/Ubuntu
package `14.2.0+19`), binutils 2.42, and picolibc 1.8.9 built from source (meson,
`--buildtype=minsize`, tinystdio, `-msave-restore`); pass its prefix as `PICO`. Other versions build
a guest with a different hash: Debian 13's packaged picolibc 1.8.10
(`PICO=/usr/lib/picolibc/riscv64-unknown-elf`) gives `bbb96472…`. The default CPU mode does
not need a toolchain; it uses the committed ELF.

The notebook [`reproduce.ipynb`](reproduce.ipynb) runs the same stages and includes the Python
dependency cell.

### GPU modes

```sh
python reproduce.py --wad /path/to/doom1.wad --mode short   # 700k tokens; a few frames
python reproduce.py --wad /path/to/doom1.wad --mode full    # 49.8M tokens; about 3 h on the run GPU
```

Both modes use the published run's arguments: `--boot-frame 1 --pair-layers auto --skip-math
--stock 2000 --every 65536 --compare-frames 1000 --png-scale 2`, checkpointing and `--resume`.

The megakernel is one persistent cooperative CUDA launch, one CTA per SM. This circuit's run used
101,376 bytes of dynamic shared memory per CTA and peaked at 5.75 GiB of device memory during
planning/execution. Treat 8 GiB VRAM and an L4-class or newer NVIDIA GPU as the practical minimum;
the shared-memory requirement excludes older small GPUs such as a GTX 1060. The kernel is compiled
for the local device architecture with the nvcc matching torch's CUDA major version. The full run
was tested only on the RTX PRO 6000 Blackwell (sm_120, CUDA 13 torch stack) listed above. Other
GPUs are untested even when they satisfy the memory requirements.

### Prebuilt assets

The 3.95 GiB weights and the 45 MiB teaser video are deliberately not in git. They are attached
to the release [`e1m5-run-v1`](https://github.com/ash-eriga/Doom-On-Qwen/releases/tag/e1m5-run-v1):

- `packed-e1m5.pt.gz` — gzip-compressed emitted weights
- `doom-e1m5-every2.elf` — path-neutral guest ELF
- `playpal.wad` — small WAD containing the Doom palette used for PNG colours
- `qwen-on-doom.mp4` — the teaser rendered by [`video/`](video)
- `SHA256SUMS`

The reproduction does not require these assets: it builds and emits locally. They are a convenience
for owners of machines without a RISC-V toolchain or enough CPU RAM. To check a download:

```sh
sha256sum -c SHA256SUMS
gunzip -c packed-e1m5.pt.gz | sha256sum   # 025813c972be4d57da694cc5830f74d3f0b0b53b533256a0a203f2aaa02e4712
```

## The video project

[`video/`](video) contains the complete teaser source (excluding generated frames, output and
`node_modules`). From this repository checkout:

```sh
cd video
./build.sh
```

It renders `out/qwen-on-doom.mp4`, a contact sheet, and runs pixel and format checks. The gameplay
frames, token counts and network structure are read from this repository's `run/` and `reference/`
directories. Node.js, npm, ffmpeg and a Chromium build supported by `playwright-core` are required.

## Repository layout

| path | contents |
|---|---|
| [`run/`](run) | the 120 final frames, complete log and result JSON |
| [`oracle/`](oracle) | strict MD5 oracle and checker for the new run |
| [`reference/`](reference) | exact frame-token counts, game-state trace, kill contact sheet and network-structure JSON |
| [`reproduce.py`](reproduce.py), [`reproduce.sh`](reproduce.sh), [`reproduce.ipynb`](reproduce.ipynb) | hardware-agnostic reproduction |
| [`video/`](video) | teaser source |
| [`doom-lx/port`](doom-lx/port) | the engine: DoomGeneric port for LX, emitter, megakernel and GPU checker |
| [`lxsrc/`](lxsrc) | vendored linuxformer LX source used by the emit and checker |
| [`extras/modal/`](extras/modal) | the original Modal script, kept only as a non-required example |
| [`doom-lx/oracle/`](doom-lx/oracle) | oracle of the older verified/chunked run, retained for history |
| [`docs/HISTORY.md`](docs/HISTORY.md) | the older run and why the numbers differ |

## Credits and license

- linuxformer by itsrealranky (MIT): LX machine and megakernel lineage
- Qwenputer by divagr1925 (MIT): CPU-in-weights emit techniques
- DoomGeneric by ozkl; Doom © id Software (GPL-2.0)
- original engine fork: Franzferdinan51/qwenputer-doom
- Qwen model architecture: Apache-2.0

Code written for this repository is under [0BSD](LICENSE). That license does not cover Doom,
DoomGeneric or binaries derived from them; see [`doom-lx/CREDITS.md`](doom-lx/CREDITS.md).
