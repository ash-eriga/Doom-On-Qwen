// Checks the deliverable. Exits non-zero on any failure.
//  1. out/qwen-on-doom.mp4: H.264 1920x1080 yuv420p 30 fps, exactly TOTAL frames, duration TOTAL/30 s; AAC 48 kHz stereo.
//  2. Gameplay order: across the render, the game frame index never goes backwards, stays in 2..121,
//     and every frame 2..TL.LAST_SHOWN appears (later ones are under the blood and end card).
//  3. Gameplay pixels: on every "pure" frame (game in the 9x window, nothing over it) each output pixel
//     inside the window equals the source pixel (scanline rows: equal to round(0.8 * source) +-1).
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as TL from '../src/timeline.mjs';

const here = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const repo = path.resolve(here, '..');
let fail = 0;
const ok = (c, msg) => { console.log((c ? 'PASS ' : 'FAIL ') + msg); if (!c) fail++; };

// ---- 1. container
const mp4 = path.join(here, 'out', 'qwen-on-doom.mp4');
const pr = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-count_frames', '-show_streams', '-show_format', '-of', 'json', mp4]));
const v = pr.streams.find((s) => s.codec_type === 'video'), a = pr.streams.find((s) => s.codec_type === 'audio');
ok(v.codec_name === 'h264' && v.profile === 'High', `video codec ${v.codec_name} ${v.profile}`);
ok(v.width === 1920 && v.height === 1080, `video size ${v.width}x${v.height}`);
ok(v.pix_fmt === 'yuv420p', `pix_fmt ${v.pix_fmt}`);
ok(v.r_frame_rate === '30/1' && v.avg_frame_rate === '30/1', `frame rate ${v.r_frame_rate} (avg ${v.avg_frame_rate})`);
ok(+v.nb_read_frames === TL.TOTAL, `decoded frames ${v.nb_read_frames} == ${TL.TOTAL}`);
const want = TL.TOTAL / TL.FPS;
ok(Math.abs(+v.duration - want) < 1 / TL.FPS, `video duration ${(+v.duration).toFixed(3)} s == ${want.toFixed(3)} s`);
ok(a && a.codec_name === 'aac' && +a.sample_rate === 48000 && a.channels === 2, `audio ${a?.codec_name} ${a?.sample_rate} Hz ${a?.channels} ch`);
ok(a && Math.abs(+a.duration - want) < 0.05, `audio duration ${(+a?.duration).toFixed(3)} s`);
ok(Math.abs(+pr.format.duration - want) < 0.05, `container duration ${(+pr.format.duration).toFixed(3)} s`);
const st = spawnSync('ffmpeg', ['-hide_banner', '-nostats', '-i', mp4, '-map', '0:a', '-af', 'astats=measure_perchannel=none', '-f', 'null', '-'], { encoding: 'utf8' }).stderr;
const apk = +((/Peak level dB:\s*(-?[\d.]+)/.exec(st) || [])[1] ?? NaN);
ok(apk <= -0.5, `decoded audio peak ${apk.toFixed(2)} dBFS (<= -0.5, no codec clicks)`);
const mb = fs.statSync(mp4).size / 1e6;
ok(mb < 512, `file size ${mb.toFixed(1)} MB (X limit 512 MB)`);

// ---- 2. schedule as rendered
const log = JSON.parse(fs.readFileSync(path.join(here, 'build', 'render-log.json'), 'utf8'));
const seen = new Set(); let prev = 0, mono = true, all = true;
for (let n = 0; n < TL.TOTAL; n++) {
  const r = log.frames[n]; if (!r) { all = false; continue; }
  if (r.f == null) continue;
  if (r.f < prev || r.f < 2 || r.f > TL.LAST_SHOWN) mono = false;
  prev = r.f; seen.add(r.f);
}
ok(all, `render log covers all ${TL.TOTAL} frames`);
ok(mono, `game frames in order, within 2..${TL.LAST_SHOWN}`);
ok(seen.size === TL.LAST_SHOWN - 1, `distinct game frames shown: ${seen.size} / ${TL.LAST_SHOWN - 1}`);

// ---- 3. pixels
const raw = (file, w, h) => execFileSync('ffmpeg', ['-v', 'error', '-i', file, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], { maxBuffer: w * h * 3 + 1024 });
const src = {};
const pure = Object.values(log.frames).filter((r) => r.pure);
let bad = 0, checked = 0, px = 0;
for (const r of pure) {
  const file = path.join(here, 'build', 'frames', `f${String(r.n).padStart(4, '0')}.png`);
  const out = raw(file, 1920, 1080);
  src[r.f] ??= raw(path.join(repo, 'run', 'frames-final', `frame-${String(r.f).padStart(4, '0')}.png`), 320, 200);
  const s = src[r.f];
  let frameBad = 0;
  for (let y = 0; y < 900; y++) {
    const gy = Math.floor(y / 9), scan = y % 9 >= 7;
    for (let x = 0; x < 1440; x++) {
      const gx = Math.floor(x / 9);
      const so = ((gy * 2) * 320 + gx * 2) * 3, oo = ((90 + y) * 1920 + 240 + x) * 3;
      for (let c = 0; c < 3; c++) {
        const e = scan ? Math.round(0.8 * s[so + c]) : s[so + c];
        const d = Math.abs(out[oo + c] - e);
        if (scan ? d > 1 : d !== 0) frameBad++;
      }
      px++;
    }
  }
  if (frameBad) { bad++; if (bad < 5) console.log(`  frame n=${r.n} (game ${r.f}): ${frameBad} channel mismatches`); }
  checked++;
}
// every game frame shown entirely after the title (gone at TITLE.end+1; +2 for the shutter) and before the slow-motion push-in must be checked
const clear = TL.SCHEDULE.filter((x) => x.start >= TL.TITLE.end + 2 && x.end <= TL.SLOWMO.start - 10).map((x) => x.f);
const pureF = new Set(pure.map((r) => r.f)), missing = clear.filter((f) => !pureF.has(f));
ok(clear.length > 80 && missing.length === 0 && bad === 0, `pixel-exact gameplay on ${checked} pure frames (${(px / 1e6).toFixed(0)}M pixels), ${bad} frames off; every one of game frames ${clear[0]}-${clear[clear.length - 1]} checked${missing.length ? ', missing ' + missing.join(',') : ''}`);
console.log(fail ? `\n${fail} check(s) FAILED` : '\nall checks passed');
process.exit(fail ? 1 : 0);
