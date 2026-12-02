#!/usr/bin/env bash
# out/contact-sheet.png: 30 frames of the ENCODED video (every 29 frames, ~0.97 s), 6x5, each stamped with time and frame.
set -euo pipefail
cd "$(dirname "$0")/.."
ffmpeg -hide_banner -loglevel error -y -i out/qwen-on-doom.mp4 \
  -vf "select='not(mod(n\,29))',scale=480:-1,drawtext=font=monospace:text='%{pts\:hms} f%{eif\:n*29\:d}':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4,tile=6x5:padding=6:color=0x111111" \
  -frames:v 1 -fps_mode vfr out/contact-sheet.png
echo "wrote out/contact-sheet.png"
