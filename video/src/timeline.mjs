// Single source of truth for timing. Imported by the browser (src/main.mjs) and by node
// (audio.mjs, tools/*.mjs). Pure: no DOM, no three.js, no randomness, no clock.
//
// Every gameplay frame shown is one of run/frames-final/frame-0002..0121.png, in order.
// The schedule below only decides how long each one is held on screen.

export const W = 1920, H = 1080, FPS = 30;

// ---------------------------------------------------------------- gameplay schedule
// [game frame, output frames it stays on screen]. The run renders one frame every 2 game tics, so
// real game speed is 35/2 = 17.5 fps. Gameplay plays at 15 fps (2 output frames each, an even
// cadence), 0.86x real speed. Longer holds are the slow-motion
// section (labelled on screen). The blood burst fires on the headshot (frame 105); the frames after
// 108 are under the blood and the end card, so they are not shown.
const HOLD = [];
HOLD.push([2, 10]);                                   // locks at 9.1 s, under the title; 0.33 s, then the game moves
export const REAL = { from: 3, to: 103, num: 2, den: 1 };           // 2 output frames per game frame = 15 fps
for (let f = REAL.from; f <= REAL.to; f++) {
  const k = f - REAL.from, at = (j) => Math.round(j * REAL.num / REAL.den);
  HOLD.push([f, at(k + 1) - at(k)]);
}
// slow motion: the headshot (105) and the head coming apart (106-108)
HOLD.push([104, 8], [105, 14], [106, 10], [107, 10], [108, 14]);
export const LAST_SHOWN = 108;

export const LOCK = 273;          // 9.1 s: 3D camera locks on the screen showing frame 2
export const GAME_START = LOCK;
export const SCHEDULE = [];       // [{f, start, end}] in output frames, end exclusive
{
  let n = GAME_START;
  for (const [f, d] of HOLD) { SCHEDULE.push({ f, start: n, end: n + d }); n += d; }
}
export const GAME_END = SCHEDULE[SCHEDULE.length - 1].end;
export const startOf = (f) => SCHEDULE.find((s) => s.f === f).start;

/** game frame on screen at output frame n (integer n; never interpolated), or null */
export function gameFrameAt(n) {
  if (n < GAME_START || n >= GAME_END) return null;
  for (const s of SCHEDULE) if (n >= s.start && n < s.end) return s.f;
  return null;
}

// "IT RUNS DOOM." slams 3 frames before the lock, while the camera settles; it leaves over frames 3-4
export const TITLE = { start: LOCK - 3, end: startOf(3) + 6 };
export const SLAM = TITLE.start;                                    // impact: shake, aberration, sound
// the gameplay HUD builds in after the lock (brackets are already there: they ride the 3D screen in)
export const HUD_IN = { top: [LOCK + 4, LOCK + 12], bars: [LOCK + 8, LOCK + 26] };
export const BLOOD = { start: startOf(105) + 6, len: 30 };          // the blood bursts with the headshot
export const END = { start: BLOOD.start + 22 };                     // end card fades up under the blood
export const SLOWMO = { start: startOf(104), end: END.start };      // label shown in this window
export const TOTAL = END.start + 128;

// ---------------------------------------------------------------- copy (see README "Claims")
// {NAME} fields are filled at render time from reference/net-structure/scene-e1m5.json (src/scene.mjs).
export const OPEN_CAPTIONS = [
  { a: 6,   b: 31,  kicker: 'QWEN3.5 ARCHITECTURE · {LAYERS} LAYERS', text: 'THIS IS A NEURAL NETWORK.' },
  { a: 41,  b: 63,  kicker: 'WEIGHTS COMPILED, NOT LEARNED', text: 'NOBODY TRAINED IT.' },
  { a: 80,  b: 124, kicker: '{HEADS} HEADS · {UNITS} MLP UNITS', text: 'ITS WEIGHTS ARE A RISC-V CPU.' },
  { a: 134, b: 176, kicker: 'EACH OUTPUT IS THE NEXT INPUT', text: 'ONE TOKEN AT A TIME.' },
  { a: 190, b: 220, kicker: 'FRAMEBUFFER · {FBBYTES} BYTES · {FBHEADS} HEADS OF LAYER {FBLAYER}', text: 'ITS MEMORY HOLDS THE SCREEN.' },
];
export const GAME_CAPTIONS = [
  { a: startOf(3) + 6, b: startOf(3) + 92, kicker: 'SEQUENTIAL · MODEL-ALONE', text: 'EVERY TOKEN IS THE MODEL’S OWN OUTPUT, FED BACK IN.' },
  { a: startOf(3) + 102, b: startOf(104) - 6, kicker: 'CHECKED EVERY FRAME', text: 'ALL 120 FRAMES MATCH THE CPU REFERENCE, BYTE FOR BYTE.' },
];
export const END_LINES = [
  { a: 26, cls: 'big',  text: 'RAN INSIDE A 23-LAYER QWEN3.5 MODEL' },
  { a: 40, cls: 'mono', text: '{TOTAL} TOKENS · SEQUENTIAL · EACH ONE ITS OWN OUTPUT' },
  { a: 52, cls: 'dim',  text: 'E1M5 · 120 FRAMES · BYTE-IDENTICAL TO THE CPU REFERENCE' },
  { a: 66, cls: 'url',  text: 'github.com/ash-eriga/Doom-On-Qwen' },
];

// ---------------------------------------------------------------- tokens (reference/frame-tokens.csv)
export function parseTokens(csvText) {
  const lines = csvText.trim().split(/\r?\n/);
  const head = lines[0].split(',');
  const iF = head.indexOf('frame'), iT = head.indexOf('tokens_since_frame1');
  if (iF < 0 || iT < 0) throw new Error('frame-tokens.csv: missing columns');
  const since = {};
  for (const l of lines.slice(1)) { const c = l.split(','); since[+c[iF]] = +c[iT]; }
  const per = {};
  for (let f = 2; f <= 121; f++) per[f] = since[f] - since[f - 1];
  let maxF = 2; for (let f = 2; f <= 121; f++) if (per[f] > per[maxF]) maxF = f;
  return { since, per, total: since[121], maxF, max: per[maxF] };
}
export const fmt = (x) => Math.round(x).toLocaleString('en-US');

// ---------------------------------------------------------------- the opener's 3D scene (src/scene.mjs)
// The network lies along +x: layer L at x = layerX(L). Each layer is a ring of 16 attention-head
// slots (the host's key heads) and, just after it, a disc of MLP units, one dot per unit.
export const NET = { layers: 23, pitch: 0.9, ringR: 0.62, slots: 16, unitR0: 0.85, unitA: 0.00219 };
export const layerX = (L) => (L - (NET.layers - 1) / 2) * NET.pitch;
export const X_IN = layerX(0) - 1.3, X_OUT = layerX(NET.layers - 1) + 1.3;
/** disc radius of a layer with n MLP units (constant area per unit: the disc's area is the count) */
export const discR = (n) => Math.sqrt(NET.unitR0 * NET.unitR0 + n * NET.unitA);
/** head slot k's angle in its ring (slot 12 faces +z, toward the lock camera) */
export const slotAngle = (k) => (k - 12) * 2 * Math.PI / NET.slots;

// shots, in output frames (end exclusive). One hard cut, 0 -> 1: the sub-frames of a frame are
// clamped into that frame's shot, so motion blur never mixes two shots. Shot 1 is one continuous
// move from the whole machine down the stack to layer 20 and into the screen (lock).
export const SHOTS = [
  { name: 'inside',  a: 0,   b: 72 },    // 0.0-2.4 s  along the stack beside the first token
  { name: 'machine', a: 72,  b: TOTAL }, // 2.4-9.1 s  the whole network, the loop, then the flight to layer 20 -> frame 2 (lock)
];
export const shotIndex = (n) => { for (let i = SHOTS.length - 1; i >= 0; i--) if (n >= SHOTS[i].a) return i; return 0; };
/** sub-frame time u (frames) kept inside the shot of output frame n */
export function clampToShot(u, n) {
  const s = SHOTS[shotIndex(n)];
  return Math.min(Math.max(u, s.a), s.b - 1e-3);
}

// the screen the camera locks on (frame 2), facing +z in front of layer 20's ring
// it hangs above the ring, so the heads below project up onto it
export const SCREEN = { c: [layerX(20), 1.3, 2.6], w: 2.4 };        // height = w * 100/160
export const LOCK_FOV = 40;
// distance at which the screen's 100 rows fill 900 of the 1080 output rows
export const LOCK_DIST = (SCREEN.w * 0.625) * (H / 900) / (2 * Math.tan((LOCK_FOV / 2) * Math.PI / 180));

// ---------------------------------------------------------------- the token
// One closed loop: the stack (input -> output along the axis), then the arc back over the top.
// P(t) counts loops; frac(P) < LOOP_IN is the stack part. One token at a time: P is monotone and
// there is only ever one head on the loop. Stylized timing: the run made ~415k tokens per frame.
export const LOOP_IN = 0.45;
const S1 = { t0: 0.3, v: 5.3 };                    // shot 1: one token, 5.3 units/s
const S2 = { t0: 2.55, pass: 1.5, k: 1.79 };       // shot 2: one pass in 1.5 s, then exponential speed-up
const r0 = LOOP_IN / S2.pass;                      // loops/s during the first pass
export function loopAt(t) {
  if (t < SHOTS[1].a / FPS) {
    const x = X_IN + S1.v * (t - S1.t0);
    return { P: t < S1.t0 ? -1 : LOOP_IN * (x - X_IN) / (X_OUT - X_IN), rate: S1.v / (X_OUT - X_IN) * LOOP_IN };
  }
  const tau = t - S2.t0;
  if (tau < 0) return { P: -1, rate: 0 };
  if (tau < S2.pass) return { P: r0 * tau, rate: r0 };
  const e = Math.exp(S2.k * (tau - S2.pass));
  return { P: LOOP_IN + r0 / S2.k * (e - 1), rate: r0 * e };
}
/** x of the token on the axis, or null when it is on the arc / not yet in */
export function tokenX(t) {
  const { P } = loopAt(t);
  if (P < 0) return null;
  const f = P - Math.floor(P);
  return f < LOOP_IN ? X_IN + (X_OUT - X_IN) * f / LOOP_IN : null;
}
/** time at which the shot-2 token first passes x (for labels and sound) */
export const passTime2 = (x) => S2.t0 + S2.pass * (x - X_IN) / (X_OUT - X_IN);
/** times (s) at which the token passes each layer in shot 1 and shot 2's first pass */
export function layerPasses() {
  const out = [];
  for (let L = 0; L < NET.layers; L++) {
    const t1 = S1.t0 + (layerX(L) - X_IN) / S1.v;
    if (t1 < SHOTS[1].a / FPS) out.push({ t: t1, layer: L, shot: 0 });
    out.push({ t: passTime2(layerX(L)), layer: L, shot: 1 });
  }
  return out.sort((a, b) => a.t - b.t);
}
/** times (s) at which a shot-2 token re-enters the input (each loop closing), up to t1 */
export function loopClosings(t1) {
  const out = [];
  for (let k = 1; ; k++) {
    // invert P(t) = k on the exponential branch
    const tau = S2.pass + Math.log(1 + (k - LOOP_IN) * S2.k / r0) / S2.k;
    const t = S2.t0 + tau;
    if (t > t1) return out;
    out.push(t);
  }
}

// ---------------------------------------------------------------- memory -> screen (shot 3)
// The camera leaves the wide shot at FLY_FROM and reaches layer 20 at MEM.arrive. The framebuffer's
// 3 RAM heads light up; byte i (address order, i = 0..15,999) leaves its head at launchAt(i) and lands
// on its pixel flyDur later, so frame 2 builds row by row from the top (ram246 -> rows 0-27, ram247 ->
// 27-78, ram248 -> 78-99). Each pixel flashes as it lands and has settled to its exact value
// `flash` s later; the last one settles well before the lock.
export const FLY_FROM = 5.8;                     // s: frame 174
export const MEM = {
  dim: [6.3, 7.2],        // the rest of the network goes dark as the camera arrives
  glow: [6.75, 7.2],      // the framebuffer's 3 heads light up
  arrive: 7.2,
  glass: [6.9, 7.25],     // the empty screen (and its brackets) appear above the ring
  fly: [7.15, 8.3],       // launch of the first and of the last byte
  flyDur: 0.32,           // each byte's flight
  flash: 0.16,            // a landed pixel's flash decays to its exact value in this time
};
export const launchAt = (i, n) => MEM.fly[0] + (i / (n - 1)) * (MEM.fly[1] - MEM.fly[0]);
/** how many of n bytes (address order) have landed by time t */
export function bytesLanded(t, n) {
  const k = (t - MEM.flyDur - MEM.fly[0]) / (MEM.fly[1] - MEM.fly[0]) * (n - 1);
  return k < 0 ? 0 : Math.min(n, Math.floor(k + 1e-9) + 1);
}
export const LETTERBOX_OPEN = [6.75, 7.4];

// ---------------------------------------------------------------- camera
// keys per shot: t (s), p (camera), q (look-at, also the focus point), fov, ap (lens radius,
// world units; depth of field by sub-frame lens sampling + point-sprite circles of confusion)
const L20 = layerX(20), SC = SCREEN.c;
export const CAM_SHOTS = [
  [ // from behind the input, down the stack: the token flies away into the layers (focus follows it)
    { t: 0.0, p: [-16.4, 0.9, 2.4], q: [-11.2, 0.0, 0.0], fov: 34, ap: 0.014 },
    { t: 1.2, p: [-14.9, 1.5, 4.6], q: [-5.8, 0.0, 0.0], fov: 33, ap: 0.014 },
    { t: 2.4, p: [-11.6, 2.4, 8.2], q: [-1.2, 0.0, 0.0], fov: 32, ap: 0.014 },
  ],
  [ // the whole machine, side-on: anatomy, then the loop speeding up (used up to FLY_FROM)
    { t: 2.4, p: [-8.0, 6.2, 27.0], q: [1.3, 0.7, 0.0], fov: 33, ap: 0.02 },
    { t: 6.2, p: [-5.6, 8.4, 30.0], q: [1.3, 1.3, 0.0], fov: 33, ap: 0.02 },
  ],
];
// From FLY_FROM the same shot flies on: down to the stack, along it past the bare rings of L14-L19,
// round to the front of layer 20 (the heads below, the screen above), then into the screen.
// The first key is the wide shot's pose and velocity at FLY_FROM (C1 join, no cut); the last is the
// lock pose, reached at rest.
const FLY_KEYS = [
  { t: 6.55, p: [-0.6, 3.4, 13.0], q: [6.0, 0.3, 0.0], fov: 34, ap: 0.016 },
  { t: 7.0, p: [L20 - 3.0, 0.9, 8.4], q: [L20 - 0.4, 0.6, 1.4], fov: 36, ap: 0.008 },
  { t: 7.45, p: [L20 - 1.5, 0.35, 8.1], q: [L20 - 0.45, 0.68, 1.6], fov: 37.5, ap: 0.002 },
  { t: 8.3, p: [L20 - 0.95, 0.5, 7.6], q: [L20 - 0.3, 0.8, 1.8], fov: 38, ap: 0.001 },
  { t: LOCK / FPS, p: [SC[0], SC[1], SC[2] + LOCK_DIST], q: SC, fov: LOCK_FOV, ap: 0 },
];

const val = (k, name) => [].concat(k[name]);
function hermite(keys, name, t) {
  const n = keys.length;
  if (t <= keys[0].t) return val(keys[0], name);
  if (t >= keys[n - 1].t) return val(keys[n - 1], name);
  let i = 0; while (t > keys[i + 1].t) i++;
  const k0 = keys[i], k1 = keys[i + 1];
  const h = k1.t - k0.t, s = (t - k0.t) / h;
  // monotone (Fritsch-Carlson / PCHIP) tangents: C1 in time, no overshoot per component,
  // zero velocity at the ends (so the lock pose is reached at rest) unless a key gives its own (k.m)
  const tan = (j) => {
    if (keys[j].m) return val(keys[j].m, name);
    if (j === 0 || j === n - 1) return val(keys[j], name).map(() => 0);
    const a = val(keys[j - 1], name), b = val(keys[j], name), c = val(keys[j + 1], name);
    const h0 = keys[j].t - keys[j - 1].t, h1 = keys[j + 1].t - keys[j].t;
    return b.map((_, k) => {
      const d0 = (b[k] - a[k]) / h0, d1 = (c[k] - b[k]) / h1;
      if (d0 * d1 <= 0) return 0;
      const w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
      return (w1 + w2) / (w1 / d0 + w2 / d1);
    });
  };
  const p0 = val(k0, name), p1 = val(k1, name), m0 = tan(i), m1 = tan(i + 1);
  const s2 = s * s, s3 = s2 * s;
  const h00 = 2 * s3 - 3 * s2 + 1, h10 = s3 - 2 * s2 + s, h01 = -2 * s3 + 3 * s2, h11 = s3 - s2;
  return p0.map((_, c) => h00 * p0[c] + h10 * h * m0[c] + h01 * p1[c] + h11 * h * m1[c]);
}
const NAMES = ['p', 'q', 'fov', 'ap'];
const poseOf = (keys, t) => Object.fromEntries(NAMES.map((k) => [k, hermite(keys, k, t)]));
// the flight's first key: the wide shot at FLY_FROM, with its velocity
const FLY = (() => {
  const e = 1e-4, a = poseOf(CAM_SHOTS[1], FLY_FROM - e), b = poseOf(CAM_SHOTS[1], FLY_FROM + e);
  const k0 = { t: FLY_FROM, ...poseOf(CAM_SHOTS[1], FLY_FROM), m: {} };
  for (const k of NAMES) k0.m[k] = b[k].map((v, i) => (v - a[k][i]) / (2 * e));
  return [k0, ...FLY_KEYS.map((k) => ({ ...k, p: k.p, q: k.q, fov: [k.fov], ap: [k.ap] }))];
})();
/** camera at time t (s) within shot `shot` (index into SHOTS) */
export function cameraAt(t, shot) {
  const keys = shot === 1 && t > FLY_FROM ? FLY : CAM_SHOTS[shot];
  return { p: hermite(keys, 'p', t), q: hermite(keys, 'q', t), fov: hermite(keys, 'fov', t)[0], ap: hermite(keys, 'ap', t)[0] };
}

// ---------------------------------------------------------------- in-game events (for sound)
// From reference/fast.trace and the frames: health 100 -> 94 at frame 77 (sergeant's hit),
// pistol flash 91-93, "YOU GOT THE SHOTGUN!" at 103, kill at 105 (shotgun, head), gib 109-111.
export const GAME_EVENTS = {
  sergeantFire: [77, 80],
  pistol: [91],
  pickup: 103,
  shotgun: 105,
};

// ---------------------------------------------------------------- end-card drips (shared with audio)
export function hash1(n) { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }
