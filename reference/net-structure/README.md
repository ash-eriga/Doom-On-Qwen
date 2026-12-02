# Real structure of the 23-layer model (for the 3D scene)

- `layers-e1m5.json`: per-layer structure read from this run's `packed.pt` (sha256 `025813c9…`) by
  `extract_layers.py` (adapted from `original-edit/net3d/extract_layers.py`):
  heads, out heads, FFN units, nonzeros and bytes per layer; the head (`w_head` 460,032 × 227 rows×cols, bf16);
  `hidden` 3840; `meta` (16 key heads × 256 dims, 128 value heads × 128 dims per layer slot).
  Totals: 23 layers, 258 heads, 36,719 FFN units, 3,462,858 nonzeros (layer weights; the head adds 20.7M).
- `scene-e1m5.json` (by `extract_scene.py`): every head and every FFN unit of the 23 layers with the
  lx node it implements, its function group, and per unit the fan-in (nonzeros of its gate/up rows
  in `packed.pt`). RAM / ROM heads carry their guest address range. Also where the framebuffer
  lives (`framebuffer.heads`). This is what the teaser's 3D opener draws.
- `find_fb.py`: steps the reference machine to frame 2 and reads the framebuffer pointer
  (0x801ecef8, 16,000 bytes).
- `dims-by-level.json`: the compiled circuit (lx `core.build`, RAM `0x1fb340`) grouped by circuit level,
  with the kind (`token`/`head`/`ffn`) and name prefixes of the dims computed at each level.

Per-layer heads / FFN units (layer: heads, units):

```
 0:10,510   1:4,1216   2:5,466    3:0,3177   4:2,7044   5:2,8102   6:8,4633   7:16,6539
 8:16,2238  9:16,560  10:16,1    11:16,1    12:16,4    13:16,123  14:16,0    15:16,0
16:16,0    17:16,0    18:16,0    19:16,0    20:16,0    21:3,715   22:0,1390
```

Reading of `dims-by-level.json` (circuit levels; a model layer is one attention (Gated DeltaNet head)
step plus one MLP step, so level ≈ 2·layer+1 for heads and 2·layer+2 for FFN — verify against
`lx/lx/core.py` and `lx/lx/emit.py` in Doom-On-Qwen/lxsrc before putting a label on screen):

- levels 0–4: token features, lag/time/anchor heads (look back at recent tokens), counters
- 5–8: ROM fetch, PC, instruction decode (`uop`, `rs`, `imm`, `rd`, `tgt`, `link`)
- 9–20: register read (`x`), ALU (`add`, `mul`, `div`, `shL`/`shR`, `logic`, `amo`), CSRs, traps (`mtip`, `cause`)
- 22–28: interrupt, refresh, fetch, exit
- 43–46: memory read (`mem` → `val`) and output `code`

The machine state (registers, RAM) is not stored in weights; it lives in the token stream and the
recurrent state, and attention heads read it back. Layers 14–20 are 16 heads each with no MLP.

The lx source is public in this repository under `lxsrc/`; it can be regenerated with
`doom-lx/ops/work/make_lxsrc.sh`.

## Layer map, verified (2026-12-02)

`extract_scene.py` builds the lx circuit (`core.build(Config(ram_size=0x1fb340, text_end=0x38000))`)
and places nodes as `lx.ir.Graph._place` does: a head at sublayer `s` (odd) is in layer `(s-1)/2`,
an FFN node at sublayer `s` (even) in layer `s/2-1`; `emit.emit_layers` writes them in node order.
Checks that pass: per-layer heads and units equal `packed.pt`'s for all 23 layers, and for all
36,719 units the lx gate expression has as many terms as the packed gate row has nonzeros (a constant
counts as its bf16 parts, as `emit.row` splits it). So unit *i* of layer *L* is the *i*-th lx unit.

| layer | attention heads (lx names) | MLP units by function |
|---|---|---|
| 0 | 10: anchor, counters, time, WFI, lag, RX, IR (instruction from RAM) | 510 token state |
| 1 | 4: anchor (high), time (high), tick, RX | 1,216 PC word W = anchor + n |
| 2 | 5: **ROM** ×4 (the program text, 229,376 B), quotient digits | 466 nibbles to bits (fetch) |
| 3 | 0 | 3,177: **decode** (uop, rs, rd, imm, branch/jump targets) |
| 4 | 2: **register file** (2 read ports) | 7,044: **ALU** (add, mul, AMO) 6,776; targets 264 |
| 5 | 2: CSR, match | 8,102: ALU (div, mul, shifts, logic) 7,078; timer/CSR 1,024 |
| 6 | 8: CSRs, LR reservation | 4,633: ALU 4,304 (div, mul, shift, store data) |
| 7 | 16 **RAM** | 6,539: ALU 6,414 (mul, div) |
| 8 | 15 RAM + 1 CSR | 2,238: ALU 1,941, CSR 289 |
| 9 | 16 RAM | 560: div 285, CSR / timer 275 |
| 10–12 | 16 RAM each | 1, 1, 4 (interrupt, refresh, fetch / exec start) |
| 13 | 16 RAM | 123 output code (exit, early part) |
| 14–20 | 16 RAM each | 0 |
| 21 | 3 RAM | 715: the loaded value (`val`, `fits`) |
| 22 | 0 | 1,390: **output** code (the next token) |

RAM: 226 heads × 8,192 B (2,048 words) cover guest RAM from 0x80038000 (TEXT_END) to the end of
RAM; the program text below TEXT_END is the 4 ROM heads. Per `lx/core.py` a RAM head is a table in
the Gated DeltaNet state: its initial state is the RAM snapshot, a store writes it, a load reads it.
The framebuffer (0x801ecef8, 16,000 B) is in heads ram246, ram247, ram248 = layer 20, head slots
11–13 (4,360 + 8,192 + 3,448 bytes).
