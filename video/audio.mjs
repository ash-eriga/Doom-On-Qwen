// Procedural score + sound design. Deterministic (seeded PRNG), no samples, no network.
//   node audio.mjs            -> build/audio.wav (48 kHz, stereo, float -> 24-bit PCM)
// Cues come from src/timeline.mjs (same numbers the picture uses) and from
// build/render-log.json (end-card drip times, which depend on the rendered logo mask).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as TL from './src/timeline.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const SR = 48000, DUR = TL.TOTAL / TL.FPS, N = Math.round(DUR * SR);
const L = new Float32Array(N), R = new Float32Array(N);
const RL = new Float32Array(N), RR = new Float32Array(N);    // reverb send
const tokens = TL.parseTokens(fs.readFileSync(path.join(here, '..', 'reference', 'frame-tokens.csv'), 'utf8'));
const log = JSON.parse(fs.readFileSync(path.join(here, 'build', 'render-log.json'), 'utf8'));
const DRIPS = (log.info.dripTimes || []).slice().sort((a, b) => a - b);

let seed = 0x9e3779b9;
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const noise = () => rnd() * 2 - 1;
const T = (frames) => frames / TL.FPS;              // output frame -> seconds
const sf = (f) => T(TL.startOf(f));                 // game frame on screen -> seconds
const db = (x) => Math.pow(10, x / 20);
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };

// ---------------------------------------------------------------- biquad
function biquad(type, f, q = 0.707) {
  const w = 2 * Math.PI * Math.min(f, SR * 0.45) / SR, c = Math.cos(w), s = Math.sin(w), a = s / (2 * q);
  let b0, b1, b2, a0, a1, a2;
  if (type === 'lp') { b0 = (1 - c) / 2; b1 = 1 - c; b2 = b0; }
  else if (type === 'hp') { b0 = (1 + c) / 2; b1 = -(1 + c); b2 = b0; }
  else { b0 = a; b1 = 0; b2 = -a; }
  a0 = 1 + a; a1 = -2 * c; a2 = 1 - a;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  const k = { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 };
  const fn = (x) => { const y = k.b0 * x + k.b1 * x1 + k.b2 * x2 - k.a1 * y1 - k.a2 * y2; x2 = x1; x1 = x; y2 = y1; y1 = y; return y; };
  fn.set = (nf, nq = q) => { const g = biquad(type, nf, nq); Object.assign(k, g.k); };
  fn.k = k;
  return fn;
}

/** add a mono voice: gen(i, t) -> sample; pan -1..1; send = reverb amount */
function voice(t0, dur, gen, { gain = 1, pan = 0, send = 0.2 } = {}) {
  const i0 = Math.max(0, Math.round(t0 * SR)), n = Math.round(dur * SR);
  const gl = gain * Math.cos((pan + 1) * Math.PI / 4), gr = gain * Math.sin((pan + 1) * Math.PI / 4);
  for (let i = 0; i < n && i0 + i < N; i++) {
    const v = gen(i, i / SR);
    L[i0 + i] += v * gl; R[i0 + i] += v * gr;
    RL[i0 + i] += v * gl * send; RR[i0 + i] += v * gr * send;
  }
}
const env = (t, a, d) => (t < a ? t / a : Math.exp(-(t - a) / d));

// ---------------------------------------------------------------- building blocks
function boom(t0, { f0 = 70, f1 = 28, dur = 1.6, gain = db(-4), click = 0.5, pan = 0, send = 0.25 } = {}) {
  let ph = 0; const lp = biquad('lp', 2400);
  voice(t0, dur, (i, t) => {
    const f = f1 + (f0 - f1) * Math.exp(-t * 5); ph += 2 * Math.PI * f / SR;
    const body = Math.sin(ph) * Math.exp(-t / (dur * 0.38));
    const ck = lp(noise()) * Math.exp(-t / 0.012) * click;
    return Math.tanh(1.6 * (body + ck));
  }, { gain, pan, send });
}
function noiseHit(t0, { dur = 0.3, f = 1500, q = 0.8, type = 'lp', gain = db(-10), decay = 0.08, pan = 0, send = 0.3, drive = 1 } = {}) {
  const fl = biquad(type, f, q);
  voice(t0, dur, (i, t) => Math.tanh(drive * fl(noise())) * env(t, 0.002, decay), { gain, pan, send });
}
function clang(t0, { base = 190, dur = 2.2, gain = db(-16), pan = 0, send = 0.5 } = {}) {
  const parts = [1, 1.83, 2.69, 3.84, 5.41, 7.13].map((m, k) => ({ f: base * m * (1 + 0.004 * k), a: 1 / (1 + k * 0.7), d: dur / (1 + k * 0.6) }));
  const ph = parts.map(() => rnd() * 6.28);
  voice(t0, dur, (i, t) => parts.reduce((s, p, k) => s + p.a * Math.sin(ph[k] + 2 * Math.PI * p.f * t) * Math.exp(-t / p.d), 0) * env(t, 0.001, dur), { gain, pan, send });
}
function ping(t0, f, { gain = db(-22), dur = 0.5, pan = 0, send = 0.45 } = {}) {
  voice(t0, dur, (i, t) => (Math.sin(2 * Math.PI * f * t) + 0.3 * Math.sin(2 * Math.PI * f * 2.01 * t) * Math.exp(-t * 18)) * env(t, 0.002, dur * 0.25), { gain, pan, send });
}
function kick(t0, { gain = db(-8) } = {}) {
  let ph = 0;
  voice(t0, 0.45, (i, t) => { const f = 42 + 90 * Math.exp(-t * 32); ph += 2 * Math.PI * f / SR;
    return Math.tanh(2.2 * Math.sin(ph) * Math.exp(-t / 0.16)) + 0.25 * noise() * Math.exp(-t / 0.004); }, { gain, send: 0.05 });
}
function whoosh(t0, dur, { f0 = 300, f1 = 4000, gain = db(-20), pan = 0, send = 0.35, rev = false } = {}) {
  const bp = biquad('bp', f0, 1.2);
  voice(t0, dur, (i, t) => {
    const k = t / dur; const kk = rev ? k : 1 - Math.pow(1 - k, 2);
    if (i % 64 === 0) bp.set(f0 * Math.pow(f1 / f0, kk), 1.2);
    const a = rev ? Math.pow(k, 2.2) : Math.sin(Math.PI * k);
    return bp(noise()) * a * 2.2;
  }, { gain, pan, send });
}

// ---------------------------------------------------------------- 1. drone bed
{
  const lp = biquad('lp', 200, 0.9), lp2 = biquad('lp', 200, 0.9);
  const fr = [36.71, 36.95, 55.0, 73.42];
  const ph = fr.map(() => rnd());
  const tEnd = T(TL.BLOOD.start) + 0.4;
  for (let i = 0; i < Math.round(tEnd * SR); i++) {
    const t = i / SR;
    let cut = 140 + 900 * ss(0.5, T(TL.LOCK) - 0.4, t);             // opens through the opener
    if (t > T(TL.LOCK)) cut = 420 + 260 * Math.sin(t * 0.9) ** 2;   // gameplay
    const slow = ss(T(TL.SLOWMO.start) - 0.2, T(TL.SLOWMO.start), t) * (1 - ss(T(TL.SLOWMO.end) - 0.1, T(TL.SLOWMO.end) + 0.05, t));
    cut = cut * (1 - 0.75 * slow);
    if (i % 32 === 0) { lp.set(cut, 0.9); lp2.set(cut, 0.9); }
    let s = 0;
    for (let k = 0; k < fr.length; k++) { ph[k] = (ph[k] + fr[k] / SR) % 1; s += (2 * ph[k] - 1) * (k === 3 ? 0.35 : 1); }
    const sub = Math.sin(2 * Math.PI * 36.71 * t) * 0.9;
    let g = db(t < T(TL.LOCK) ? -16 : -21) * ss(0, 2.0, t) * (1 - ss(tEnd - 0.4, tEnd, t));
    g *= 1 - 0.85 * (ss(T(TL.SLAM) - 0.12, T(TL.SLAM) - 0.02, t) * (1 - ss(T(TL.SLAM), T(TL.SLAM) + 0.02, t)));  // the suck before the slam
    const v = (lp2(lp(s)) * 0.6 + sub * 0.5) * g;
    L[i] += v; R[i] += v; RL[i] += v * 0.12; RR[i] += v * 0.12;
  }
}

// ---------------------------------------------------------------- 2. data texture (opener sparse; gameplay = tokens per frame)
{
  const hp = biquad('hp', 2500, 0.7);
  for (let i = 0; i < Math.round(T(TL.BLOOD.start) * SR); i++) {
    const t = i / SR, n = Math.floor(t * TL.FPS);
    const f = TL.gameFrameAt(n);
    const slow = f && n >= TL.SLOWMO.start && n < TL.SLOWMO.end;
    // opener: sparse, thickening with the loop; a burst while the framebuffer's bytes fly to the screen (launch window + flight)
    const fly = ss(TL.MEM.fly[0], TL.MEM.fly[0] + 0.25, t) * (1 - ss(TL.MEM.fly[1] + TL.MEM.flyDur - 0.1, TL.MEM.fly[1] + TL.MEM.flyDur + 0.05, t));
    const rate = f ? (slow ? 10 : 30 + 170 * tokens.per[f] / tokens.max) : 12 + 30 * ss(1.5, 5.0, t) + 520 * fly;
    const v = rnd() < rate / SR ? 1 : 0;
    const x = hp(v * (rnd() < 0.5 ? 1 : -1) * 3 + noise() * 0.004);
    const g = db(f ? -21 : -19) * ss(0.2, 1.5, t);
    const pan = Math.sin(t * 3.1) * 0.6;
    L[i] += x * g * (1 - pan) * 0.7; R[i] += x * g * (1 + pan) * 0.7;
  }
}

// ---------------------------------------------------------------- 3. opener
for (const c of TL.OPEN_CAPTIONS) whoosh(T(c.a) - 0.15, 0.9, { f0: 600, f1: 5000, gain: db(-19), pan: -0.3 });
// the token passes the layers: one ping per layer, climbing a D minor scale (shot 1 quiet, shot 2's first pass full)
{
  const scale = [0, 2, 3, 5, 7, 8, 10];
  for (const p of TL.layerPasses()) {
    const i = p.layer, deg = scale[i % 7] + 12 * Math.floor(i / 7);
    const f = 146.83 * Math.pow(2, deg / 12);
    ping(p.t, f, { gain: db((p.shot === 0 ? -29 : -21) + i * 0.12), pan: -0.6 + 1.2 * (i / 22), dur: p.shot === 0 ? 0.5 : 0.9 });
  }
}
// the wide reveal (cut 0 -> 1)
whoosh(T(TL.SHOTS[1].a) - 0.35, 1.6, { f0: 200, f1: 1800, gain: db(-17) });
// each loop closing (output -> next input): a thump, faster and faster, softer as they crowd; they
// fade out as the camera leaves the wide shot (the loop keeps running, far behind)
TL.loopClosings(6.6).forEach((t, k) => {
  const g = 1 - ss(TL.FLY_FROM, 6.6, t);
  if (g > 0.02) boom(t, { f0: 150, f1: 55, dur: 0.14, gain: db(-12 - 0.25 * k) * g, click: 0.7, pan: k % 2 ? 0.4 : -0.4, send: 0.12 });
});
// the flight down the stack to layer 20: a long doppler whoosh, low to high, panned with the move
{
  const t0 = TL.FLY_FROM, d = TL.MEM.arrive - t0 + 0.25;
  whoosh(t0, d, { f0: 120, f1: 2600, gain: db(-12), send: 0.3 });
  whoosh(t0 + 0.2, d - 0.2, { f0: 300, f1: 6500, gain: db(-19), pan: 0.35, send: 0.4 });
  boom(TL.MEM.arrive - 0.02, { f0: 95, f1: 38, dur: 0.9, gain: db(-11), click: 0.25, send: 0.4 });   // arrival
}
// the framebuffer's heads light up: a glass tone
clang(TL.MEM.glow[0] + 0.05, { base: 392, dur: 1.6, gain: db(-21), pan: 0.15, send: 0.7 });
// the bytes: one tick per screen row landing (100 rows), pitch climbing with the row, panned left to
// right across the row; a soft ping as each head starts firing (its first byte)
{
  const N = 16000;
  for (let y = 0; y < 100; y++) {
    const t = TL.launchAt(y * 160, N) + TL.MEM.flyDur, f = 520 * Math.pow(2, 2.2 * y / 99);
    let ph = 0;
    voice(t, 0.05, (i, tt) => { ph += 2 * Math.PI * f / SR; return Math.sin(ph) * Math.exp(-tt / 0.012) + 0.3 * noise() * Math.exp(-tt / 0.003); },
      { gain: db(-27), pan: (y % 2 ? 0.35 : -0.35), send: 0.25 });
  }
  let o = 0;
  [{ b: 4360, f: 587.3 }, { b: 8192, f: 698.5 }, { b: 3448, f: 880 }].forEach((h, j) => {
    ping(TL.launchAt(o, N), h.f, { gain: db(-20), dur: 0.7, pan: -0.2 + 0.2 * j, send: 0.6 }); o += h.b;
  });
}
// riser through the bytes' flight, cut dead just before the slam
{
  const t0 = TL.MEM.fly[0] - 0.3, t1 = T(TL.SLAM) - 0.08;
  whoosh(t0, t1 - t0, { f0: 250, f1: 9000, gain: db(-11), rev: true, send: 0.2 });
  let ph = 0;
  voice(t0, t1 - t0, (i, t) => { const k = t / (t1 - t0); const f = 80 * Math.pow(2, 3.2 * k * k); ph += 2 * Math.PI * f / SR;
    return Math.tanh(1.5 * Math.sin(ph) + 0.6 * Math.sin(2 * ph)) * k * k; }, { gain: db(-15), send: 0.15 });
}

// ---------------------------------------------------------------- 4. the slam: "IT RUNS DOOM." (the camera settles on the lock)
{
  const t = T(TL.SLAM);
  boom(t, { f0: 90, f1: 26, dur: 2.6, gain: db(-1.5), click: 1.0, send: 0.3 });
  noiseHit(t, { dur: 0.5, f: 900, q: 0.6, gain: db(-6), decay: 0.12, drive: 3, send: 0.5 });
  clang(t, { base: 98, dur: 2.8, gain: db(-14), send: 0.6 });
  clang(t + 0.004, { base: 146.8, dur: 2.0, gain: db(-19), pan: 0.4, send: 0.6 });
}

// ---------------------------------------------------------------- 5. gameplay: pulse, bass line, events
{
  const g0 = sf(3), gEnd = T(TL.SLOWMO.start);
  const bpm = 120, beat = 60 / bpm;
  for (let k = 0, t = g0; t < gEnd - 0.01; k++, t = g0 + k * beat / 2) {
    if (k % 2 === 0) kick(t, { gain: db(-11 + 3 * ss(sf(60), sf(100), t)) });
    else noiseHit(t, { dur: 0.06, f: 8000, type: 'hp', gain: db(-30 + 4 * ss(sf(60), sf(100), t)), decay: 0.015, pan: 0.25, send: 0.05 });
  }
  // bass: D . D . F . E . (one note per bar), saw through a moving lowpass
  const notes = [36.71, 36.71, 43.65, 41.2];
  const lp = biquad('lp', 300, 2.5);
  let ph = 0;
  voice(g0, gEnd - g0, (i, t) => {
    const bar = Math.floor(t / (beat * 4)), f = notes[bar % 4] * 2;
    ph = (ph + f / SR) % 1;
    const inBeat = (t % (beat / 2)) / (beat / 2);
    if (i % 32 === 0) lp.set(180 + 900 * Math.exp(-inBeat * 4) * (0.4 + 0.6 * ss(sf(55), sf(100), g0 + t)), 2.5);
    return Math.tanh(1.5 * lp(2 * ph - 1)) * (0.6 + 0.4 * Math.exp(-inBeat * 3));
  }, { gain: db(-17), send: 0.08 });
  // tension pad once the sergeant shows up (frame ~65)
  const pt0 = sf(64);
  voice(pt0, gEnd - pt0 + 0.3, (i, t) => {
    const a = ss(0, 2.5, t) * (1 - ss(gEnd - pt0, gEnd - pt0 + 0.3, t));
    const tr = 0.6 + 0.4 * Math.sin(2 * Math.PI * 7 * t);
    return (Math.sin(2 * Math.PI * 293.66 * t) + Math.sin(2 * Math.PI * 311.13 * t) * 0.7 + Math.sin(2 * Math.PI * 440 * t * (1 + 0.002 * t)) * 0.4) * a * tr;
  }, { gain: db(-33), send: 0.6 });
}
// sergeant fires (frames 77, 80; the player takes the hit at 77), pistol (91), shotgun pickup (103)
for (const f of TL.GAME_EVENTS.sergeantFire) { noiseHit(sf(f), { dur: 0.35, f: 1400, gain: db(-12), decay: 0.07, drive: 2.5, pan: 0.15 }); boom(sf(f), { f0: 120, f1: 50, dur: 0.25, gain: db(-14), click: 0.3 }); }
boom(sf(77) + 0.03, { f0: 70, f1: 40, dur: 0.3, gain: db(-12), click: 0 });
for (const f of TL.GAME_EVENTS.pistol) { noiseHit(sf(f), { dur: 0.3, f: 2600, q: 0.7, gain: db(-10), decay: 0.05, drive: 3 }); boom(sf(f), { f0: 160, f1: 60, dur: 0.2, gain: db(-14), click: 0.6 }); }
{
  const t = sf(TL.GAME_EVENTS.pickup);
  noiseHit(t + 0.02, { dur: 0.08, f: 3500, q: 3, type: 'bp', gain: db(-14), decay: 0.012, drive: 4 });
  noiseHit(t + 0.16, { dur: 0.1, f: 2200, q: 3, type: 'bp', gain: db(-12), decay: 0.02, drive: 4 });
  clang(t + 0.16, { base: 820, dur: 0.4, gain: db(-26) });
}

// ---------------------------------------------------------------- 6. slow motion: heartbeat, reversed swell, the shot, the gib
{
  const s0 = T(TL.SLOWMO.start), shot = sf(TL.GAME_EVENTS.shotgun), s1 = T(TL.SLOWMO.end);
  for (let t = s0 + 0.05; t < s1; t += 0.86) { boom(t, { f0: 60, f1: 38, dur: 0.35, gain: db(-10), click: 0.1, send: 0.1 }); boom(t + 0.22, { f0: 55, f1: 36, dur: 0.3, gain: db(-15), click: 0.05, send: 0.1 }); }
  whoosh(shot - 0.45, 0.45, { f0: 200, f1: 3000, gain: db(-16), rev: true, send: 0.3 });
  // the shotgun, slowed: a long dark boom with a torn top
  boom(shot, { f0: 85, f1: 22, dur: 3.2, gain: db(-1), click: 1.2, send: 0.45 });
  noiseHit(shot, { dur: 1.4, f: 700, q: 0.5, gain: db(-5), decay: 0.32, drive: 4, send: 0.6 });
  noiseHit(shot, { dur: 0.2, f: 5000, type: 'hp', gain: db(-14), decay: 0.03, drive: 2 });
  clang(shot, { base: 61, dur: 3.0, gain: db(-16), send: 0.7 });
  // the gib is the blood burst (section 7), 6 output frames after the shot
}

// ---------------------------------------------------------------- 7. gib wipe -> end card
{
  const tb = T(TL.BLOOD.start), te = T(TL.END.start);
  boom(tb, { f0: 110, f1: 30, dur: 1.4, gain: db(-3), click: 1.0, send: 0.4 });
  for (let k = 0; k < 9; k++) noiseHit(tb + k * 0.045 + rnd() * 0.02, { dur: 0.35, f: 400 + rnd() * 900, q: 1.4, type: 'bp', gain: db(-11 - k * 0.7), decay: 0.07, drive: 3, pan: (rnd() - 0.5) * 1.4, send: 0.4 });
  // logo: the last hit, then a low chord that hangs to the end
  boom(te, { f0: 75, f1: 24, dur: 3.5, gain: db(-2.5), click: 0.6, send: 0.5 });
  clang(te, { base: 73.4, dur: 4.0, gain: db(-15), send: 0.8 });
  const chord = [73.42, 110.0, 146.83, 174.61, 220.0, 329.63];
  const tEnd = DUR;
  const lp = biquad('lp', 600, 0.7);
  const ph = chord.map(() => rnd());
  voice(te, tEnd - te, (i, t) => {
    let s = 0;
    for (let k = 0; k < chord.length; k++) { ph[k] = (ph[k] + chord[k] * (1 + 0.003 * Math.sin(t * 0.7 + k)) / SR) % 1; s += (2 * ph[k] - 1) / (1 + k * 0.4); }
    if (i % 64 === 0) lp.set(300 + 1200 * ss(0, 1.5, t) * (1 - 0.5 * ss(2, tEnd - te, t)), 0.7);
    return lp(s) * ss(0, 0.6, t) * (1 - ss(tEnd - te - 1.3, tEnd - te - 0.05, t));
  }, { gain: db(-23), send: 0.6 });
  // drips: a soft plink as each drop lets go (thinned so they don't clutter)
  DRIPS.filter((t, k) => t < DUR - 0.3 && k % 2 === 0).slice(0, 14).forEach((t, k) => {
    let ph2 = 0;
    voice(t, 0.25, (i, tt) => { const f = 900 + 1400 * (1 - Math.exp(-tt * 40)) + (k % 5) * 90; ph2 += 2 * Math.PI * f / SR; return Math.sin(ph2) * Math.exp(-tt / 0.05); },
      { gain: db(-27), pan: ((k * 0.37) % 1) * 1.2 - 0.6, send: 0.7 });
  });
}

// ---------------------------------------------------------------- reverb (Freeverb-style) + master
function reverb(inp, combs, aps) {
  const out = new Float32Array(N);
  const cb = combs.map((d) => ({ buf: new Float32Array(d), i: 0, f: 0 }));
  const ab = aps.map((d) => ({ buf: new Float32Array(d), i: 0 }));
  const fb = 0.86, damp = 0.3;
  for (let n = 0; n < N; n++) {
    const x = inp[n] * 0.12;
    let s = 0;
    for (const c of cb) { const y = c.buf[c.i]; c.f = y * (1 - damp) + c.f * damp; c.buf[c.i] = x + c.f * fb; c.i = (c.i + 1) % c.buf.length; s += y; }
    for (const a of ab) { const y = a.buf[a.i]; const v = -s + y; a.buf[a.i] = s + y * 0.5; a.i = (a.i + 1) % a.buf.length; s = v; }
    out[n] = s;
  }
  return out;
}
const k = SR / 44100;
const combsL = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617].map((d) => Math.round(d * k * 1.3));
const combsR = combsL.map((d) => d + Math.round(23 * k));
const apL = [556, 441, 341, 225].map((d) => Math.round(d * k)), apR = apL.map((d) => d + Math.round(23 * k));
const wl = reverb(RL, combsL, apL), wr = reverb(RR, combsR, apR);
const hpL = biquad('hp', 25, 0.7), hpR = biquad('hp', 25, 0.7);
const buf = Buffer.alloc(44 + N * 2 * 3);
let peak = 0;
const outL = new Float32Array(N), outR = new Float32Array(N);
for (let n = 0; n < N; n++) {
  const fade = 1 - ss(DUR - 0.25, DUR, n / SR);
  outL[n] = Math.tanh(hpL(L[n] + wl[n] * 0.9) * 1.1) * fade;
  outR[n] = Math.tanh(hpR(R[n] + wr[n] * 0.9) * 1.1) * fade;
  peak = Math.max(peak, Math.abs(outL[n]), Math.abs(outR[n]));
}
const norm = 0.89 / peak;   // peak-normalise; loudness is set by encode.sh (two-pass loudnorm)
buf.write('RIFF', 0); buf.writeUInt32LE(36 + N * 6, 4); buf.write('WAVE', 8); buf.write('fmt ', 12);
buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(2, 22); buf.writeUInt32LE(SR, 24);
buf.writeUInt32LE(SR * 6, 28); buf.writeUInt16LE(6, 32); buf.writeUInt16LE(24, 34); buf.write('data', 36); buf.writeUInt32LE(N * 6, 40);
for (let n = 0, o = 44; n < N; n++) {
  for (const v of [outL[n], outR[n]]) { const s = Math.max(-8388607, Math.min(8388607, Math.round(v * norm * 8388607))); buf.writeIntLE(s, o, 3); o += 3; }
}
fs.mkdirSync(path.join(here, 'build'), { recursive: true });
fs.writeFileSync(path.join(here, 'build', 'audio.wav'), buf);
console.log(`audio.wav: ${DUR.toFixed(3)} s, ${N} samples/ch, peak ${peak.toFixed(3)} -> normalised`);
