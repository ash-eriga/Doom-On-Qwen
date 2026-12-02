# History: the older verified/chunked run

Before the sequential 23-layer E1M5 run, this repository presented an older 192×120 experiment:

- 55 circuit layers and 106.1M tokens in the long run;
- a Qwen3.5-4B-shaped machine description;
- frames 6–121 at 192×120;
- NVIDIA A100 40GB, about 19,100 tokens/s;
- a verified/chunked pipeline rather than the newer strict sequential model-alone loop.

That material is retained because it documents the project's development, but it is not the current
result. Do not use its numbers when describing the 23-layer run.

Retained artifacts:

- `doom-lx/oracle/` — the old 192×120 PPM-payload oracle, schedule and checker;
- `doom-lx/ops/work/preview/` — the old animated previews;
- `doom-lx/ops/work/runs/` — the old Colab/Kaggle drivers and notes;
- `lxsrc/results/` — linuxformer upstream result files vendored with the pinned source.

The current run differs in every important respect: 160×100 framebuffer, 23 layers, boot injected
at frame 1, every token generated sequentially by the model itself, 120 PNG frames checked against
the CPU reference, and 49,752,167 tokens for frames 2–121.
