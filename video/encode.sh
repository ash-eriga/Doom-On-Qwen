#!/usr/bin/env bash
# build/frames/f%04d.png + build/audio.wav -> out/qwen-on-doom.mp4 (1920x1080, 30 fps, H.264 High + AAC).
# Audio: two-pass EBU R128 loudnorm to -14 LUFS / -1 dBTP. AAC TNS is off: with it, ffmpeg's encoder
# put a +3.5 dBFS click at 1.3 s (verify.mjs checks the decoded peak).
set -euo pipefail
cd "$(dirname "$0")"
FRAMES=$(node -e "import('./src/timeline.mjs').then(m=>console.log(m.TOTAL))")
mkdir -p out
M=$(ffmpeg -hide_banner -nostats -i build/audio.wav -af loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
get() { echo "$M" | sed -n "s/.*\"$1\" : \"\([^\"]*\)\".*/\1/p"; }
LN="loudnorm=I=-14:TP=-1.0:LRA=11:measured_I=$(get input_i):measured_TP=$(get input_tp):measured_LRA=$(get input_lra):measured_thresh=$(get input_thresh):offset=$(get target_offset):linear=true"
ffmpeg -hide_banner -loglevel error -y \
  -framerate 30 -i build/frames/f%04d.png -i build/audio.wav \
  -map 0:v -map 1:a -frames:v "$FRAMES" \
  -vf "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p" \
  -c:v libx264 -preset slow -crf 16 -profile:v high -level 4.2 -tune film \
  -x264-params "keyint=60:min-keyint=30:threads=1" -maxrate 24M -bufsize 36M \
  -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -af "$LN,aresample=48000" -c:a aac -b:a 256k -ar 48000 -ac 2 -aac_tns 0 \
  -fflags +bitexact -flags:v +bitexact -flags:a +bitexact -map_metadata -1 \
  -movflags +faststart out/qwen-on-doom.mp4
echo "encoded out/qwen-on-doom.mp4"
