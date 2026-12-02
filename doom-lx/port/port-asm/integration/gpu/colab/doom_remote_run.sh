#!/usr/bin/env bash
set -u
cd /content
echo "[remote] start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
rm -rf /content/Doom-On-Qwen
git clone --depth 1 https://github.com/ash-eriga/Doom-On-Qwen /content/Doom-On-Qwen || exit 20
cd /content/Doom-On-Qwen/doom-lx/port || exit 21
RES=doom160 bash port-asm/integration/gpu/setup_gpu.sh --no-check || exit 22
OUT=/content/doomjob
mkdir -p "$OUT/frames"
echo "[remote] validation start $(date -u +%FT%TZ)"
build/gpu/venv/bin/python port-asm/integration/gpu/mega_check.py \
  --elf build/doom-lf-fast.elf --packed build/gpu/packed-doom160.pt \
  --wad build/gpu/playpal.wad --fb-w 160 --fb-h 100 --keys "" \
  --pair-layers auto --skip-math --stock 0 --boot-frame 1 \
  --every 65536 --tokens 75000000 --png-max 230 --png-scale 3 \
  --png-dir "$OUT/frames" \
  --checkpoint "$OUT/doom160-ckpt.pt" --checkpoint-every 5000000 --resume \
  --out "$OUT/doom160-22s.json"
rc=$?
echo "[remote] validation exit=$rc $(date -u +%FT%TZ)"
cd /content
rm -f /content/doomjob-artifacts.tgz
(cd /content/doomjob && tar -czf /content/doomjob-artifacts.tgz run.log doom160-22s.json frames 2>/dev/null) || true
echo "[remote] artifacts ready $(date -u +%FT%TZ)"
exit "$rc"
