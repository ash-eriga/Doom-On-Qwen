#!/usr/bin/env bash
# One command: rebuild out/qwen-on-doom.mp4 (+ contact sheet + checks) from source.
set -euo pipefail
cd "$(dirname "$0")"
[ -d node_modules ] || npm ci
rm -rf build/frames build/render-log.json
node render.mjs                 # build/frames/f0000..f0648.png + build/render-log.json
node audio.mjs                  # build/audio.wav (needs render-log.json for the drip cues)
./encode.sh                     # out/qwen-on-doom.mp4
./tools/contact-sheet.sh        # out/contact-sheet.png
node tools/verify.mjs           # format, frame count, duration, gameplay order + pixels
