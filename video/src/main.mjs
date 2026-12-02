// Compositor. For each output frame n it renders subFrames(n) sub-frames spread over a 180° shutter,
// each one = 3D scene (opener) or graded surround, + the gameplay layer, + the 2D HUD,
// and averages them in a float buffer (motion blur + 3D anti-aliasing). A final pass adds
// grain, vignette and chromatic aberration OUTSIDE the gameplay picture only.
//
// Gameplay pixels: the game frame is chosen from the integer n (never per sub-frame, never
// blended), sampled with texelFetch (nearest), and written with weight 1: inside the window
// at 9x, output = source pixel exactly, except the 2-of-9 scanline rows (tools/verify.mjs).
import * as THREE from 'three';
import * as TL from './timeline.mjs';
import { Machine } from './scene.mjs';
import { Hud, WINDOW } from './hud.mjs';

const { W, H, FPS } = TL;
const SUB = 6, SUB_OPEN = 12, SHUTTER = 0.5;
// the opener takes more sub-frames: they also sample the lens (depth of field)
const subFrames = (n) => (n < TL.LOCK + 6 ? SUB_OPEN : SUB);
const SCAN = 0.2;     // scanline gaps: rows 7-8 of every 9 output rows are x0.8
const JIT = [[0.25, -0.17], [-0.33, 0.28], [0.08, 0.42], [-0.12, -0.38], [0.41, 0.12], [-0.45, -0.05]];
const halton = (i, b) => { let f = 1, r = 0; for (; i > 0; i = Math.floor(i / b)) { f /= b; r += f * (i % b); } return r; };
const JIT_OPEN = Array.from({ length: SUB_OPEN }, (_, i) => [halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5]);
// lens samples: a Vogel disc, the sample order scrambled against the time order
const LENS = Array.from({ length: SUB_OPEN }, (_, i) => {
  const k = (i * 5) % SUB_OPEN, r = Math.sqrt((k + 0.5) / SUB_OPEN), a = k * Math.PI * (3 - Math.sqrt(5));
  return [r * Math.cos(a), r * Math.sin(a)];
});
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };

const VS = `in vec3 position; in vec2 uv; out vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const COMPOSE_FS = /* glsl */`
precision highp float; precision highp int;
uniform sampler2D t3d; uniform float a3d; uniform float exposure; uniform float grade;
uniform highp sampler2D tGame; uniform vec4 rect; uniform float gameA; uniform float scan;
uniform sampler2D tGlow; uniform float glowA;
uniform sampler2D tHud; uniform vec2 shake; uniform float weight; uniform float flash;
in vec2 vUv; out vec4 o;
vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0); }
vec3 toSRGB(vec3 l){ return mix(l*12.92, 1.055*pow(l, vec3(1.0/2.4))-0.055, step(0.0031308, l)); }
void main(){
  vec2 px = vec2(vUv.x * ${W}.0, (1.0 - vUv.y) * ${H}.0);      // top-left origin
  vec2 sp = px - shake;
  vec3 c = vec3(0.0);
  if (a3d > 0.0) {
    vec3 hdr = texture(t3d, vec2(sp.x / ${W}.0, 1.0 - sp.y / ${H}.0)).rgb * exposure;
    vec3 g3 = toSRGB(aces(hdr));
    // grade: cool the shadows a touch, keep the embers warm
    float l = dot(g3, vec3(0.2126, 0.7152, 0.0722));
    g3 += vec3(-0.010, 0.002, 0.014) * (1.0 - smoothstep(0.0, 0.35, l)) * grade;
    c = g3 * a3d;
  }
  vec2 g = (sp - rect.xy) / rect.zw;
  if (a3d < 1.0) {
    // surround: near-black, lit by a soft bleed of the current game frame (bias light)
    vec2 gc = clamp(g, 0.0, 1.0);
    float dd = length((g - gc) * rect.zw);
    vec3 amb = texture(tGlow, gc).rgb;
    vec3 sur = vec3(0.012, 0.010, 0.011) + amb * amb * 0.55 * exp(-dd / 260.0) * glowA;
    vec2 q = vUv - 0.5; sur *= 1.0 - 0.5 * dot(q, q);
    sur += vec3(0.20, 0.03, 0.01) * flash;
    c += sur * (1.0 - a3d);
  }
  if (gameA > 0.0 && g.x >= 0.0 && g.y >= 0.0 && g.x < 1.0 && g.y < 1.0) {
    ivec2 tp = ivec2(floor(g * vec2(160.0, 100.0))) * 2;                // run frames are 320x200 = 2x nearest
    vec3 gc = texelFetch(tGame, tp, 0).rgb;
    float rowf = fract(g.y * 100.0);
    float sl = 1.0 - scan * step(7.0 / 9.0, rowf);
    c = mix(c, gc * sl, gameA);
  }
  vec4 h = texture(tHud, px / vec2(${W}.0, ${H}.0));
  c = mix(c, h.rgb, h.a);
  o = vec4(c * weight, weight);
}`;

const FINAL_FS = /* glsl */`
precision highp float;
uniform sampler2D tAcc; uniform vec4 rect; uniform float gameA; uniform float prot; uniform float frame; uniform float ca; uniform float vign; uniform float grain; uniform vec2 shake;
in vec2 vUv; out vec4 o;
float hash12(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
void main(){
  vec2 px = vec2(vUv.x * ${W}.0, (1.0 - vUv.y) * ${H}.0);
  vec3 c = texture(tAcc, vUv).rgb;
  vec2 g = (px - shake - rect.xy) / rect.zw;
  bool inside = g.x >= 0.0 && g.y >= 0.0 && g.x < 1.0 && g.y < 1.0;
  // the game picture (and, just before the lock, the 3D screen that becomes it) is kept clean
  float keep = inside ? 1.0 - prot : 1.0;
  if (keep > 0.0) {
    vec2 d = vUv - 0.5;
    if (ca > 0.0) { c.r = mix(c.r, texture(tAcc, vUv - d * ca).r, keep); c.b = mix(c.b, texture(tAcc, vUv + d * ca).b, keep); }
    float v = 1.0 - vign * pow(length(d * vec2(1.0, 0.72)) * 1.5, 2.6);
    c *= mix(1.0, clamp(v, 0.0, 1.0), keep);
    float l = dot(c, vec3(0.299, 0.587, 0.114));
    c += (hash12(px + vec2(frame * 37.0, frame * 11.0)) - 0.5) * grain * (0.35 + 0.65 * (1.0 - l)) * keep;
  }
  o = vec4(c, 1.0);
}`;

let R, machine, hud, toks, gameTex = {}, glowTex = {}, hudTex, accRT, compose, finalM, quadScene, quadCam, images = {};

async function loadImage(url) {
  const img = new Image(); img.src = url; await img.decode(); return img;
}

window.setup = async function setup() {
  await Promise.all([
    document.fonts.load('850 64px "Archivo Variable"'), document.fonts.load('900 64px "Archivo Variable"'),
    document.fonts.load('700 30px "JetBrains Mono"'), document.fonts.load('500 30px "JetBrains Mono"'),
    document.fonts.load('600 30px "JetBrains Mono"'), document.fonts.load('40px "Press Start 2P"'),
  ]);
  toks = TL.parseTokens(await (await fetch('/reference/frame-tokens.csv')).text());
  for (let f = 2; f <= 121; f++) images[f] = await loadImage(`/run/frames-final/frame-${String(f).padStart(4, '0')}.png`);
  const bad = Object.entries(images).filter(([, im]) => im.naturalWidth !== 320 || im.naturalHeight !== 200);
  if (bad.length) throw new Error('unexpected frame size: ' + bad.map(([f]) => f).join(','));

  const canvas = document.getElementById('c');
  R = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
  R.setPixelRatio(1); R.setSize(W, H, false);
  R.autoClear = false;

  for (let f = 2; f <= 121; f++) {
    const t = new THREE.Texture(images[f]);
    t.flipY = false; t.magFilter = THREE.NearestFilter; t.minFilter = THREE.NearestFilter; t.generateMipmaps = false;
    t.colorSpace = THREE.NoColorSpace; t.needsUpdate = true; gameTex[f] = t;
    const gc = document.createElement('canvas'); gc.width = 32; gc.height = 20;
    const gx = gc.getContext('2d', { willReadFrequently: true }); gx.filter = 'blur(2px)'; gx.drawImage(images[f], -4, -3, 40, 26);
    const gt = new THREE.CanvasTexture(gc); gt.flipY = false; gt.colorSpace = THREE.NoColorSpace; gt.minFilter = THREE.LinearFilter; gt.magFilter = THREE.LinearFilter; gt.generateMipmaps = false;
    glowTex[f] = gt;
  }
  const net = await (await fetch('/reference/net-structure/scene-e1m5.json')).json();
  machine = new Machine(R, net, images[2]);
  hud = new Hud(toks, machine.values(), net.framebuffer);
  hudTex = new THREE.CanvasTexture(hud.cv); hudTex.flipY = false; hudTex.colorSpace = THREE.NoColorSpace;
  hudTex.minFilter = THREE.LinearFilter; hudTex.generateMipmaps = false; hudTex.premultiplyAlpha = false;

  accRT = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter });
  compose = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: VS, fragmentShader: COMPOSE_FS, depthTest: false, depthWrite: false,
    blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
    uniforms: {
      t3d: { value: null }, a3d: { value: 0 }, exposure: { value: 1 }, grade: { value: 1 }, tGame: { value: null }, rect: { value: new THREE.Vector4() },
      gameA: { value: 0 }, scan: { value: SCAN }, tGlow: { value: null }, glowA: { value: 0 }, tHud: { value: hudTex },
      shake: { value: new THREE.Vector2() }, weight: { value: 1 / SUB }, flash: { value: 0 },
    },
  });
  finalM = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: VS, fragmentShader: FINAL_FS, depthTest: false, depthWrite: false,
    uniforms: { tAcc: { value: accRT.texture }, rect: { value: new THREE.Vector4() }, gameA: { value: 0 }, prot: { value: 0 }, frame: { value: 0 },
      ca: { value: 0 }, vign: { value: 0.5 }, grain: { value: 0.03 }, shake: { value: new THREE.Vector2() } },
  });
  quadScene = new THREE.Scene(); quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), compose); quad.frustumCulled = false; quadScene.add(quad);
  window.__quad = quad;

  const dummy = new THREE.WebGLRenderTarget(4, 4); // safe default for t3d
  compose.uniforms.t3d.value = dummy.texture;

  return {
    total: TL.TOTAL, fps: FPS, sub: SUB, subOpen: SUB_OPEN, tokens: { total: toks.total, maxF: toks.maxF, max: toks.max },
    schedule: TL.SCHEDULE, dripTimes: hud.dripTimes(), lockDist: TL.LOCK_DIST,
    labels: machine.labels.map((l) => ({ key: l.key, name: l.name, detail: l.detail, layer: l.L, t: TL.passTime2(TL.layerX(l.L)) })),
    captionValues: machine.values(), points: machine.nPoints,
  };
};

/** 0..1 weight of the 3D layer at sub-frame time u (frames) */
function a3dAt(u) { return 1 - ss(TL.LOCK - 0.5, TL.LOCK + 6, u); }
/** opacity of the crisp gameplay layer */
function gameAAt(u) { return ss(TL.LOCK - 0.5, TL.LOCK + 6, u); }

window.renderFrame = function renderFrame(n) {
  const f = TL.gameFrameAt(n) ?? (n < TL.LOCK ? 2 : 121);
  R.setRenderTarget(accRT); R.setClearColor(0x000000, 0); R.clear(true, false, false);
  let pureGame = true;
  const U = compose.uniforms;
  let lay0 = null;
  const sub = subFrames(n), shot = TL.shotIndex(n);
  U.weight.value = 1 / sub;
  for (let s = 0; s < sub; s++) {
    const u = n + ((s + 0.5) / sub - 0.5) * SHUTTER;
    const a3 = a3dAt(u), ga = gameAAt(u);
    const lay = Hud.layout(u);
    if (s === 0) lay0 = lay;
    let labels = [], quad = null;
    if (a3 > 0) {
      const t3 = TL.clampToShot(u, n) / FPS;      // motion blur never mixes two shots
      const tc = TL.clampToShot(n, n) / FPS;      // the bytes and the screen's pixels: frame centre, no smear
      const [jx, jy] = sub === SUB_OPEN ? JIT_OPEN[s] : JIT[s];
      const [lx, ly] = sub === SUB_OPEN ? LENS[s] : [0, 0];
      U.t3d.value = machine.render(t3, shot, jx, jy, lx, ly, tc);
      labels = machine.labelsAt(t3, shot);
      if (t3 >= TL.MEM.glass[0] && n < TL.LOCK) quad = machine.screenQuad(t3, shot);
    }
    hud.draw(n, u, lay, labels, quad);
    hudTex.needsUpdate = true;
    U.a3d.value = a3; U.gameA.value = ga; U.tGame.value = gameTex[f]; U.tGlow.value = glowTex[f];
    U.glowA.value = ga; U.rect.value.set(lay.x, lay.y, lay.w, lay.h); U.shake.value.set(lay.shx, lay.shy);
    const dk = u - TL.startOf(105);
    U.flash.value = dk >= 0 ? Math.exp(-dk / 4) : 0;
    U.exposure.value = 1.0;
    U.grade.value = 1 - ss(TL.LOCK - 15, TL.LOCK - 3, u);   // at the lock the 3D screen shows the game's exact colours
    R.setRenderTarget(accRT);
    window.__quad.material = compose;
    R.render(quadScene, quadCam);
    if (a3 > 0 || ga < 1 || lay.x !== WINDOW.x || lay.y !== WINDOW.y || lay.w !== WINDOW.w || lay.h !== WINDOW.h || lay.shx !== 0 || lay.shy !== 0) pureGame = false;
  }
  // final pass to the canvas
  const uc = n; // centre of shutter
  const lay = Hud.layout(uc);
  const F = finalM.uniforms;
  F.rect.value.set(lay.x, lay.y, lay.w, lay.h); F.shake.value.set(lay.shx, lay.shy);
  F.gameA.value = gameAAt(uc); F.frame.value = n;
  F.prot.value = gameAAt(uc) > 0.5 ? 1 : ss(TL.LOCK - 15, TL.LOCK - 3, uc);
  F.ca.value = 0.010 * Math.exp(-Math.max(0, uc - TL.SLAM) / 4) * (uc >= TL.SLAM - 1 ? 1 : 0)
    + 0.004 * Math.exp(-Math.max(0, uc - TL.BLOOD.start) / 6) * (uc >= TL.BLOOD.start ? 1 : 0);
  window.__quad.material = finalM;
  R.setRenderTarget(null);
  R.render(quadScene, quadCam);
  // "pure" = the gameplay sits exactly in the 9x window, nothing over it: verify.mjs checks these pixel-exact
  const overGame = n >= TL.TITLE.start && n < TL.TITLE.end + 2 || n >= TL.BLOOD.start;
  return { n, f: TL.gameFrameAt(n), pure: pureGame && !overGame && TL.gameFrameAt(n) !== null };
};
