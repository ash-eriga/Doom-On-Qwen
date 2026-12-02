// The opener's 3D scene: the 23 layers of the E1M5 model, built from
// reference/net-structure/scene-e1m5.json (lx circuit joined with this run's packed.pt).
//
// What is data and what is drawing (see README, "Opener: what is real"):
//  * per layer: one ring of 16 attention-head slots; a slot is lit iff the layer has a head there
//    (head i of a layer sits in slot i, in the order emit writes them), coloured by the head's
//    function group; then a disc with one dot per MLP unit, in the layer's real unit order
//    (phyllotaxis from the centre out), coloured by the unit's group, brightness from its fan-in.
//    Disc area is proportional to the unit count. Counts, groups, order and fan-in are data;
//    rings, discs and the spacing are layout.
//  * the residual stream is the axis; the token runs along it and back over the top (the output
//    token is the next input). Its speed is stylized.
//  * at layer 20 the 3 RAM heads that hold the framebuffer light up and its 16,000 bytes leave
//    them in address order, each coloured by the frame-2 pixel it holds, and land on that pixel of
//    the screen above the ring, which builds frame 2 row by row.
// Deterministic: no randomness except a seeded PRNG; everything is a pure function of time t.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { Pass } from 'three/addons/postprocessing/Pass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import * as TL from './timeline.mjs';

const { W, H, NET, layerX, discR, slotAngle, X_IN, X_OUT, LOOP_IN, SCREEN, MEM } = TL;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const GOLDEN = Math.PI * (3 - Math.sqrt(5));
const FLOOR_Y = -5.2;
const RING_DX = -0.12, DISC_DX = 0.10;
const NL = NET.layers;

function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// function-group colours (linear HDR, before ACES)
export const GROUP = {
  state:   [0.50, 0.30, 0.12],
  fetch:   [1.00, 0.74, 0.40],
  decode:  [1.00, 0.86, 0.62],
  regs:    [1.00, 0.96, 0.88],
  alu:     [1.00, 0.42, 0.09],
  control: [0.62, 0.22, 0.07],
  memory:  [0.26, 0.58, 1.00],
  output:  [1.00, 0.10, 0.04],
};

export function slotPos(L, k) {
  const a = slotAngle(k);
  return [layerX(L) + RING_DX, -NET.ringR * Math.sin(a), NET.ringR * Math.cos(a)];
}
export function unitPos(L, i) {
  const r = Math.sqrt(NET.unitR0 * NET.unitR0 + i * NET.unitA), a = i * GOLDEN;
  return [layerX(L) + DISC_DX, r * Math.sin(a), r * Math.cos(a)];
}

const srgb2lin = (c) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
/** the HDR value that the compositor's ACES + sRGB maps back to sRGB byte value c (0..255) */
export function invAces(c) {
  const y = Math.min(srgb2lin(c / 255), 0.9999);
  const a = 2.43 * y - 2.51, b = 0.59 * y - 0.03, k = 0.14 * y;
  return (-b - Math.sqrt(Math.max(b * b - 4 * a * k, 0))) / (2 * a);
}

const COMMON = /* glsl */`
  uniform float uMirror; uniform float uFloorY;
  float reflK(float wy){ return uMirror > 0.5 ? 0.16 * exp(-(uFloorY - wy) * 0.55) : 1.0; }
`;
const GLSL_INV_ACES = /* glsl */`
  vec3 srgb2lin(vec3 c){ return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
  vec3 invAces(vec3 c){ vec3 y = min(srgb2lin(c), vec3(0.9999));
    vec3 a = 2.43 * y - 2.51, b = 0.59 * y - 0.03, k = 0.14 * y;
    return (-b - sqrt(max(b * b - 4.0 * a * k, 0.0))) / (2.0 * a); }
`;

// point sprites with a circle of confusion: diameter = base + 2*A*fpx*|1/d - 1/fd| (scaled), energy kept
const POINT_VS = /* glsl */`
  attribute vec3 aColor; attribute float aSize; attribute float aLayer; attribute float aFB; attribute float aHead;
  uniform vec3 uHeadFire;
  uniform float uPulse[${NL}]; uniform float uLDim[${NL}]; uniform float uFpx; uniform float uFd; uniform float uAp;
  uniform float uDim; uniform float uFBGlow; uniform float uGain; uniform float uPulseGain;
  ${COMMON}
  varying vec3 vC; varying float vE;
  void main(){
    vec4 w = modelMatrix * vec4(position, 1.0);
    vec4 mv = viewMatrix * w;
    float d = max(-mv.z, 0.05);
    float base = aSize * uFpx / d;
    float b = max(base, 1.6);
    float coc = 1.4 * uAp * uFpx * abs(1.0 / d - 1.0 / uFd);
    float sz = b + coc;
    gl_PointSize = sz;
    vE = min(1.0, 1.6 / sz);
    int li = int(aLayer + 0.5);
    float p = uPulse[li];
    vec3 c = aColor * (1.0 + uPulseGain * p) + vec3(0.30, 0.22, 0.14) * p * uPulseGain * length(aColor) * 0.25;
    c *= mix(uDim * uLDim[li], 1.0, aFB);
    c += aFB * uFBGlow * vec3(1.6, 1.05, 0.55);
    if (aHead > 0.5) c += aFB * uHeadFire[int(aHead - 0.5)] * vec3(2.4, 1.7, 1.0);   // the head whose bytes are leaving
    float e = (base / b) * (base / b);            // sub-pixel points: dimmer, not smaller
    if (base >= 1.6) e = 1.0;
    e *= (b / sz) * (b / sz);                     // spread over the circle of confusion
    vC = c * e * uGain * reflK(w.y);
    gl_Position = projectionMatrix * mv;
  }`;
const POINT_FS = /* glsl */`
  varying vec3 vC; varying float vE;
  void main(){
    float r = length(gl_PointCoord - 0.5) * 2.0;
    float a = 1.0 - smoothstep(1.0 - vE, 1.0, r);
    if (a <= 0.0) discard;
    gl_FragColor = vec4(vC * a, 1.0);
  }`;

function additive(mat) {
  mat.transparent = true; mat.depthWrite = false; mat.depthTest = true;
  mat.blending = THREE.CustomBlending; mat.blendEquation = THREE.AddEquation;
  mat.blendSrc = THREE.OneFactor; mat.blendDst = THREE.OneFactor;
  return mat;
}

/** renders the mirror image (reflection in the floor), then the scene */
class TwoPass extends Pass {
  constructor(m) { super(); this.m = m; this.needsSwap = false; }
  render(renderer, writeBuffer, readBuffer) {
    const m = this.m;
    renderer.setRenderTarget(readBuffer);
    renderer.setClearColor(0x000000, 1);
    renderer.clear(true, true, true);
    m.mirror(true); renderer.render(m.scene, m.camera);
    renderer.clear(false, true, false);
    m.mirror(false); renderer.render(m.scene, m.camera);
  }
}

export class Machine {
  /** data: scene-e1m5.json; frame2: the run's frame 2 (320x200 image) */
  constructor(renderer, data, frame2) {
    this.R = renderer;
    this.data = data;
    this.scene = new THREE.Scene();
    this.root = new THREE.Group(); this.scene.add(this.root);
    this.camera = new THREE.PerspectiveCamera(36, W / H, 0.05, 400);
    this.pcam = new THREE.PerspectiveCamera(36, W / H, 0.05, 400);   // un-jittered, for label anchors
    this.U = {
      uPulse: { value: new Array(NL).fill(0) }, uLDim: { value: new Array(NL).fill(1) }, uFpx: { value: 1000 }, uFd: { value: 10 }, uAp: { value: 0 },
      uMirror: { value: 0 }, uFloorY: { value: FLOOR_Y }, uDim: { value: 1 }, uFBGlow: { value: 0 },
      uGain: { value: 1 }, uPulseGain: { value: 1.1 }, uT: { value: 0 }, uTc: { value: 0 }, uHeadFire: { value: new THREE.Vector3() },
    };
    this.rnd = mulberry32(0x2323);
    this.fb = data.framebuffer;
    this.#network();
    this.#lines();
    this.#loop();
    this.#memory(frame2);
    this.#screen(frame2);
    this.#dust();
    this.#floorAndSky();

    const rt = new THREE.WebGLRenderTarget(W, H, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(renderer, rt);
    this.composer.renderToScreen = false;
    this.composer.addPass(new TwoPass(this));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(W, H), 0.5, 0.55, 0.6);
    this.composer.addPass(this.bloom);
    this.labels = this.#labelSpecs();
  }

  // ------------------------------------------------------------------ heads, sockets and MLP units
  #network() {
    const P = [], C = [], S = [], Ly = [], F = [], Hd = [];
    const push = (p, c, s, L, fb = 0, hd = 0) => { P.push(...p); C.push(...c); S.push(s); Ly.push(L); F.push(fb); Hd.push(hd); };
    const fbIdx = new Map(this.fb.heads.map((h, j) => [`${h.layer}:${h.index}`, j]));
    const fbSet = new Set(fbIdx.keys());
    this.fbBeads = [];
    for (const lay of this.data.layers) {
      const L = lay.layer;
      // head slots
      for (let k = 0; k < NET.slots; k++) {
        const h = lay.heads[k];
        const p = slotPos(L, k);
        if (!h) { push(p, [0.03, 0.027, 0.025], 0.045, L); continue; }
        const g = GROUP[h.group];
        const isFB = fbSet.has(`${L}:${k}`);
        if (isFB) this.fbBeads.push(p);
        push(p, g.map((v) => v * 0.8), 0.09 + 0.005 * h.vheads, L, 0);
        if (isFB) push(p, [0, 0, 0], 0.16, L, 1, fbIdx.get(`${L}:${k}`) + 1);   // the framebuffer heads' glow (at layer 20)
      }
      // MLP units, in unit order
      if (!lay.units) continue;
      const fin = lay.unit_fanin;
      let lo = Infinity, hi = 0;
      for (const v of fin) { const l = Math.log(1 + v); lo = Math.min(lo, l); hi = Math.max(hi, l); }
      let i = 0;
      for (const [grp, , count] of lay.unit_runs) {
        const g = GROUP[grp];
        for (let j = 0; j < count; j++, i++) {
          const f = hi > lo ? (Math.log(1 + fin[i]) - lo) / (hi - lo) : 0.5;
          const k = 0.35 + 0.65 * f;
          push(unitPos(L, i), g.map((v) => v * k * 0.42), 0.026, L);
        }
      }
      if (i !== lay.units) throw new Error(`unit runs of L${L} cover ${i} of ${lay.units}`);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    geo.setAttribute('aColor', new THREE.Float32BufferAttribute(C, 3));
    geo.setAttribute('aSize', new THREE.Float32BufferAttribute(S, 1));
    geo.setAttribute('aLayer', new THREE.Float32BufferAttribute(Ly, 1));
    geo.setAttribute('aFB', new THREE.Float32BufferAttribute(F, 1));
    geo.setAttribute('aHead', new THREE.Float32BufferAttribute(Hd, 1));
    const mat = additive(new THREE.ShaderMaterial({ uniforms: this.U, vertexShader: POINT_VS, fragmentShader: POINT_FS }));
    const pts = new THREE.Points(geo, mat); pts.frustumCulled = false;
    this.root.add(pts);
    this.nPoints = S.length;
  }

  // ------------------------------------------------------------------ ring lines, head spokes, disc rims
  #lines() {
    const P = [], C = [], Ly = [];
    const seg = (a, b, c, L) => { P.push(...a, ...b); C.push(...c, ...c); Ly.push(L, L); };
    const circle = (x, r, c, L, n = 96) => {
      for (let i = 0; i < n; i++) {
        const a0 = i / n * Math.PI * 2, a1 = (i + 1) / n * Math.PI * 2;
        seg([x, r * Math.sin(a0), r * Math.cos(a0)], [x, r * Math.sin(a1), r * Math.cos(a1)], c, L);
      }
    };
    for (const lay of this.data.layers) {
      const L = lay.layer, x = layerX(L);
      circle(x + RING_DX, NET.ringR, [0.07, 0.06, 0.055], L, 64);
      lay.heads.forEach((h, k) => {
        const g = GROUP[h.group];
        seg(slotPos(L, k), [x + RING_DX, 0, 0], g.map((v) => v * 0.10), L);
      });
      if (lay.units) {
        // rim in the colour of the layer's largest unit group
        const top = Object.entries(lay.unit_groups).sort((a, b) => b[1] - a[1])[0][0];
        circle(x + DISC_DX, discR(lay.units) + 0.05, GROUP[top].map((v) => v * 0.16), L, 160);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    geo.setAttribute('aColor', new THREE.Float32BufferAttribute(C, 3));
    geo.setAttribute('aLayer', new THREE.Float32BufferAttribute(Ly, 1));
    const mat = additive(new THREE.ShaderMaterial({
      uniforms: this.U,
      vertexShader: /* glsl */`attribute vec3 aColor; attribute float aLayer; uniform float uPulse[${NL}]; uniform float uLDim[${NL}]; uniform float uDim; uniform float uPulseGain; ${COMMON}
        varying vec3 vC;
        void main(){ vec4 w = modelMatrix * vec4(position, 1.0); int li = int(aLayer + 0.5); float p = uPulse[li];
          vC = aColor * (1.0 + 1.5 * uPulseGain * p) * uDim * uLDim[li] * reflK(w.y); gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `varying vec3 vC; void main(){ gl_FragColor = vec4(vC, 1.0); }`,
    }));
    const lines = new THREE.LineSegments(geo, mat); lines.frustumCulled = false;
    this.root.add(lines);
  }

  // ------------------------------------------------------------------ the loop: residual axis + feedback arc + token
  #loop() {
    const cx = (X_IN + X_OUT) / 2;
    const pts = [
      [X_OUT, 0], [X_OUT + 0.9, 0.35], [X_OUT + 1.5, 1.6], [X_OUT + 1.1, 3.6], [X_OUT - 1.6, 5.3],
      [cx + 5.5, 5.95], [cx, 6.05], [cx - 5.5, 5.95], [X_IN + 1.6, 5.3], [X_IN - 1.1, 3.6], [X_IN - 1.5, 1.6], [X_IN - 0.9, 0.35], [X_IN, 0],
    ].map(([x, y]) => new THREE.Vector3(x, y, 0));
    this.arc = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    const axis = new THREE.LineCurve3(new THREE.Vector3(X_IN, 0, 0), new THREE.Vector3(X_OUT, 0, 0));
    const vs = /* glsl */`uniform float uS0; uniform float uS1; ${COMMON} varying float vS; varying float vY;
      void main(){ vS = mix(uS0, uS1, uv.x); vec4 w = modelMatrix * vec4(position, 1.0); vY = w.y; gl_Position = projectionMatrix * viewMatrix * w; }`;
    const fs = /* glsl */`uniform float uP; uniform float uTau; uniform float uBase; uniform vec3 uCol; uniform float uHot; uniform float uDim;
      ${COMMON} varying float vS; varying float vY;
      void main(){
        float tr = 0.0;
        if (uP >= vS) tr = exp(-fract(uP - vS) / uTau);
        vec3 c = uCol * uBase + vec3(1.0, 0.62, 0.30) * tr * uHot;
        gl_FragColor = vec4(c * uDim * reflK(vY), 1.0);
      }`;
    const mk = (curve, segs, r, s0, s1, col) => {
      const u = { ...this.U, uS0: { value: s0 }, uS1: { value: s1 }, uP: this.loopP ??= { value: -1 }, uTau: this.loopTau ??= { value: 0.05 },
        uBase: { value: 0.1 }, uCol: { value: new THREE.Color(...col) }, uHot: this.loopHot ??= { value: 3 } };
      const m = new THREE.Mesh(new THREE.TubeGeometry(curve, segs, r, 10, false), additive(new THREE.ShaderMaterial({ uniforms: u, vertexShader: vs, fragmentShader: fs })));
      m.material.side = THREE.DoubleSide; m.frustumCulled = false;
      this.root.add(m); return m;
    };
    this.axisMesh = mk(axis, 400, 0.016, 0, LOOP_IN, [0.55, 0.40, 0.28]);
    this.arcMesh = mk(this.arc, 700, 0.022, LOOP_IN, 1, [1.0, 0.45, 0.14]);
    // token head: a hot core and a soft halo
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 0], 3));
    geo.setAttribute('aColor', new THREE.Float32BufferAttribute([6, 4.6, 3.0, 1.1, 0.55, 0.22], 3));
    geo.setAttribute('aSize', new THREE.Float32BufferAttribute([0.10, 0.55], 1));
    geo.setAttribute('aLayer', new THREE.Float32BufferAttribute([0, 0], 1));
    geo.setAttribute('aFB', new THREE.Float32BufferAttribute([1, 1], 1));
    geo.setAttribute('aHead', new THREE.Float32BufferAttribute([0, 0], 1));
    this.tokU = { ...this.U, uPulse: { value: new Array(NL).fill(0) }, uLDim: { value: new Array(NL).fill(1) }, uDim: { value: 1 }, uFBGlow: { value: 0 }, uGain: { value: 1 } };
    const mat = additive(new THREE.ShaderMaterial({ uniforms: this.tokU, vertexShader: POINT_VS,
      fragmentShader: /* glsl */`varying vec3 vC; varying float vE; void main(){ float r = length(gl_PointCoord - 0.5) * 2.0;
        float a = exp(-r * r * 5.0) * (1.0 - smoothstep(0.8, 1.0, r)); gl_FragColor = vec4(vC * a, 1.0); }` }));
    this.token = new THREE.Points(geo, mat); this.token.frustumCulled = false;
    this.root.add(this.token);
  }

  /** a point on the loop, f in [0, 1): [0, LOOP_IN) the axis, then the arc */
  loopPoint(f) {
    if (f < LOOP_IN) return [X_IN + (X_OUT - X_IN) * f / LOOP_IN, 0, 0];
    const v = this.arc.getPointAt(clamp((f - LOOP_IN) / (1 - LOOP_IN)));
    return [v.x, v.y, v.z];
  }

  // ------------------------------------------------------------------ memory: the framebuffer's 16,000 bytes leave their 3 RAM heads
  #memory(img) {
    const cv = document.createElement('canvas'); cv.width = 320; cv.height = 200;
    const g = cv.getContext('2d', { willReadFrequently: true }); g.drawImage(img, 0, 0);
    const px = g.getImageData(0, 0, 320, 200).data;
    this.frame2px = px;
    const { addr: FB0, bytes: FBN } = this.fb;
    const sh = SCREEN.w * 100 / 160, pix = SCREEN.w / 160;
    const P = [], Sc = [], Col = [], Ln = [];
    // each head's share of the framebuffer (in bytes, address order): for the per-head firing glow
    this.headSpan = [];
    let o = 0;
    for (const [j, h] of this.fb.heads.entries()) {
      const head = this.data.layers[h.layer].heads[h.index];
      const lo = Math.max(head.addr[0], FB0), hi = Math.min(head.addr[1], FB0 + FBN);
      if (hi - lo !== h.bytes || lo - FB0 !== o) throw new Error(`framebuffer head ${h.name}: ${hi - lo} bytes at offset ${lo - FB0}`);
      this.headSpan.push([TL.launchAt(o, FBN), TL.launchAt(o + h.bytes - 1, FBN)]);
      const bead = slotPos(h.layer, h.index);
      for (let a = lo; a < hi; a++, o++) {
        // leaves the head from its place in the head's state (word w -> value head w & 7, byte a & 3): a small nozzle
        const b = a - head.addr[0], w = b >> 2, vh = w & 7;
        P.push(bead[0] + ((b & 3) - 1.5) * 0.011, bead[1] + (vh - 3.5) * 0.009, bead[2] + 0.02);
        const x = o % 160, y = (o / 160) | 0, q = ((2 * y) * 320 + 2 * x) * 4;
        Col.push(invAces(px[q]), invAces(px[q + 1]), invAces(px[q + 2]));
        Sc.push(SCREEN.c[0] - SCREEN.w / 2 + (x + 0.5) * pix, SCREEN.c[1] + sh / 2 - (y + 0.5) * sh / 100, SCREEN.c[2] + 0.004);
        Ln.push(TL.launchAt(o, FBN));
      }
    }
    if (o !== FBN) throw new Error(`framebuffer heads cover ${o} of ${FBN} bytes`);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    geo.setAttribute('aScreen', new THREE.Float32BufferAttribute(Sc, 3));
    geo.setAttribute('aColor', new THREE.Float32BufferAttribute(Col, 3));
    geo.setAttribute('aLaunch', new THREE.Float32BufferAttribute(Ln, 1));
    const M = MEM;
    this.memU = { ...this.U, uOn: { value: 0 } };
    // bytes are placed at the frame's centre time (uTc), not per sub-frame: crisp squares, no smear
    const mat = new THREE.ShaderMaterial({
      uniforms: this.memU, depthWrite: true, depthTest: true, transparent: false,
      vertexShader: /* glsl */`attribute vec3 aScreen; attribute vec3 aColor; attribute float aLaunch;
        uniform float uTc; uniform float uFpx; uniform float uOn; ${COMMON}
        varying vec3 vC;
        void main(){
          float k = (uTc - aLaunch) / ${M.flyDur.toFixed(4)};
          if (uOn < 0.5 || k <= 0.0 || k >= 1.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vC = vec3(0.0); return; }
          // quick out of the head, eased onto the pixel
          float e = mix(k * k * (3.0 - 2.0 * k), 1.0 - (1.0 - k) * (1.0 - k), 0.5);
          vec3 mid = mix(position, aScreen, 0.5) + vec3(0.0, 0.25, 0.85);
          vec3 p = mix(mix(position, mid, e), mix(mid, aScreen, e), e);
          vec4 w = modelMatrix * vec4(p, 1.0);
          vec4 mv = viewMatrix * w;
          float d = max(-mv.z, 0.05);
          float sizeW = ${pix.toFixed(5)} * mix(0.45, 0.72, e);   // smaller than a pixel in flight: dots, not a sheet
          gl_PointSize = max(sizeW * uFpx / d, 1.5);
          // the byte's own colour, lifted so dark pixels still read; white-hot as it leaves the head
          float l = dot(aColor, vec3(0.2126, 0.7152, 0.0722));
          vec3 c = max(mix(vec3(l), aColor, 1.6), 0.0) * 2.4 + 0.035 * normalize(aColor + 1e-4);   // hue kept, saturation lifted
          c += vec3(1.5, 1.1, 0.7) * pow(1.0 - k, 4.0);
          vC = c * reflK(w.y);
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: /* glsl */`varying vec3 vC; void main(){ gl_FragColor = vec4(vC, 1.0); }`,
    });
    this.mem = new THREE.Points(geo, mat); this.mem.frustumCulled = false; this.mem.renderOrder = 3;
    this.root.add(this.mem);
  }

  // ------------------------------------------------------------------ the screen: empty glass, filled pixel by pixel as the bytes land; at the lock = the gameplay layer
  #screen(img) {
    const tex = new THREE.Texture(img);
    tex.flipY = false; tex.magFilter = THREE.NearestFilter; tex.minFilter = THREE.NearestFilter; tex.generateMipmaps = false;
    tex.colorSpace = THREE.NoColorSpace; tex.needsUpdate = true;
    this.screenU = { map: { value: tex }, uOn: { value: 0 }, uGlass: { value: 0 }, uTc: this.U.uTc, uMirror: this.U.uMirror, uFloorY: this.U.uFloorY };
    const M = MEM, N = this.fb.bytes;
    const mat = new THREE.ShaderMaterial({
      uniforms: this.screenU, transparent: true, depthWrite: false,
      vertexShader: `varying vec2 vUv; varying float vY; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vY = w.y; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: /* glsl */`uniform sampler2D map; uniform float uOn; uniform float uGlass; uniform float uTc; ${COMMON} ${GLSL_INV_ACES} varying vec2 vUv; varying float vY;
        void main(){
          if (uOn < 0.5) discard;
          // exactly what the gameplay layer shows: game pixel (x, y) at texel (2x, 2y), rows 7-8 of 9 x0.8
          vec2 g = vec2(vUv.x, 1.0 - vUv.y);
          ivec2 gp = ivec2(floor(clamp(g, 0.0, 0.99999) * vec2(160.0, 100.0)));
          // this pixel's byte (offset y*160+x) lands at launchAt(o) + flyDur
          float o = float(gp.y * 160 + gp.x);
          float land = ${M.fly[0].toFixed(4)} + o / ${(N - 1).toFixed(1)} * ${(M.fly[1] - M.fly[0]).toFixed(4)} + ${M.flyDur.toFixed(4)};
          float age = uTc - land;
          if (age < 0.0) {
            // not yet written: dark glass with a faint edge
            vec2 e = min(g, 1.0 - g) * vec2(160.0, 100.0);
            float edge = exp(-min(e.x, e.y) * 1.2);
            vec3 c = vec3(0.004, 0.005, 0.008) + vec3(0.10, 0.05, 0.015) * edge;
            gl_FragColor = vec4(c * reflK(vY), uGlass * mix(0.82, 1.0, edge));
            return;
          }
          vec3 c = texelFetch(map, gp * 2, 0).rgb;
          c *= 1.0 - 0.2 * step(7.0 / 9.0, fract(g.y * 100.0));
          vec3 h = invAces(c);
          float f = clamp(1.0 - age / ${M.flash.toFixed(4)}, 0.0, 1.0);
          h += f * f * (h * 1.3 + vec3(0.07, 0.05, 0.035));
          gl_FragColor = vec4(h * reflK(vY), 1.0);
        }`,
    });
    const m = new THREE.Mesh(new THREE.PlaneGeometry(SCREEN.w, SCREEN.w * 100 / 160), mat);
    m.position.set(...SCREEN.c); m.renderOrder = 2; m.frustumCulled = false;
    this.root.add(m);
    this.screenMesh = m;
  }

  /** the screen's 4 corners (TL, TR, BR, BL) in output pixels at time t of shot `shot` (for the HUD's brackets) */
  screenQuad(t, shot) {
    const cam = this.pcam, c = TL.cameraAt(t, shot);
    cam.position.set(...c.p); cam.up.set(0, 1, 0); cam.lookAt(...c.q); cam.fov = c.fov; cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    const hw = SCREEN.w / 2, hh = SCREEN.w * 100 / 160 / 2, v = new THREE.Vector3();
    return [[-hw, hh], [hw, hh], [hw, -hh], [-hw, -hh]].map(([x, y]) => {
      v.set(SCREEN.c[0] + x, SCREEN.c[1] + y, SCREEN.c[2]).project(cam);
      return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H];
    });
  }

  // ------------------------------------------------------------------ dust (depth cue; decorative)
  #dust() {
    const N = 1400, P = [], C = [], S = [], Ly = [], F = [];
    for (let i = 0; i < N; i++) {
      P.push(-17 + this.rnd() * 34, FLOOR_Y + 0.3 + this.rnd() * 13, -9 + this.rnd() * 20);
      const k = 0.02 + 0.05 * this.rnd();
      C.push(k * 1.0, k * 0.62, k * 0.38); S.push(0.02 + 0.02 * this.rnd()); Ly.push(0); F.push(0);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    geo.setAttribute('aColor', new THREE.Float32BufferAttribute(C, 3));
    geo.setAttribute('aSize', new THREE.Float32BufferAttribute(S, 1));
    geo.setAttribute('aLayer', new THREE.Float32BufferAttribute(Ly, 1));
    geo.setAttribute('aFB', new THREE.Float32BufferAttribute(F, 1));
    geo.setAttribute('aHead', new THREE.Float32BufferAttribute(new Array(N).fill(0), 1));
    this.dustU = { ...this.U, uPulse: { value: new Array(NL).fill(0) }, uFBGlow: { value: 0 } };   // dims with layer 0
    const mat = additive(new THREE.ShaderMaterial({ uniforms: this.dustU, vertexShader: POINT_VS, fragmentShader: POINT_FS }));
    this.dust = new THREE.Points(geo, mat); this.dust.frustumCulled = false;
    this.root.add(this.dust);
  }

  #floorAndSky() {
    this.sky = new THREE.Mesh(new THREE.SphereGeometry(200, 32, 16), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, uniforms: { uDim: this.U.uDim },
      vertexShader: `varying vec3 vD; void main(){ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: `uniform float uDim; varying vec3 vD; void main(){ float h = vD.y;
        vec3 c = mix(vec3(0.0040, 0.0026, 0.0020), vec3(0.0010, 0.0013, 0.0020), smoothstep(-0.2, 0.5, h));
        c += vec3(0.010, 0.0045, 0.002) * exp(-abs(h + 0.03) * 10.0) * smoothstep(0.0, -0.06, h);   // glow only below the horizon (seen through the floor)
        gl_FragColor = vec4(c * uDim, 1.0); }`,
    }));
    this.sky.renderOrder = -10;
    this.scene.add(this.sky);
    // the floor: a dark, slightly glossy plane; the reflection is the mirror pass seen through it
    this.floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false,
      uniforms: { uDim: this.U.uDim },
      vertexShader: `varying vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`,
      fragmentShader: `uniform float uDim; varying vec3 vW; void main(){
        float r = length(vW.xz * vec2(0.07, 0.16));
        vec3 c = vec3(0.016, 0.009, 0.005) * exp(-r * r * 2.0) * uDim;
        float a = mix(0.35, 0.92, smoothstep(0.0, 2.2, r));
        gl_FragColor = vec4(c, a); }`,
    }));
    this.floor.rotation.x = -Math.PI / 2; this.floor.position.y = FLOOR_Y; this.floor.renderOrder = -5;
    this.scene.add(this.floor);
  }

  mirror(on) {
    this.U.uMirror.value = on ? 1 : 0;
    this.root.scale.y = on ? -1 : 1;
    this.root.position.y = on ? 2 * FLOOR_Y : 0;
    this.sky.visible = on;
    this.floor.visible = !on;
    this.screenMesh.visible = !on;
  }

  // ------------------------------------------------------------------ labels (shot 2): text from the data
  #labelSpecs() {
    const d = this.data, lay = d.layers;
    const fmt = (n) => n.toLocaleString('en-US');
    const pad = (L) => `L${String(L).padStart(2, '0')}`;
    const range = (a) => (a[0] === a[a.length - 1] ? pad(a[0]) : `${pad(a[0])}–${pad(a[a.length - 1])}`);
    const unitsOf = (g) => lay.map((l) => l.unit_groups[g] || 0);
    const headsOf = (g) => lay.map((l) => l.head_groups[g] || 0);
    const argmax = (a) => a.indexOf(Math.max(...a));
    const decL = argmax(unitsOf('decode'));
    const regL = argmax(headsOf('regs'));
    const aluL = unitsOf('alu').map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const aluN = unitsOf('alu').reduce((a, b) => a + b, 0);
    const romL = d.rom.layers[0];
    const outL = argmax(unitsOf('output'));
    const ringTop = (L) => slotPos(L, 0);
    const discTop = (L, f = 1) => [layerX(L) + DISC_DX, discR(lay[L].units) * f, 0];
    const peak = argmax(lay.map((l) => l.units));
    return [
      { key: 'fetch', name: 'FETCH', detail: `${pad(romL)} · ${d.rom.heads} ROM HEADS`, L: romL, at: ringTop(romL) },
      { key: 'decode', name: 'DECODE', detail: `${pad(decL)} · ${fmt(unitsOf('decode')[decL])} UNITS`, L: decL, at: discTop(decL) },
      { key: 'regs', name: 'REGISTERS', detail: `${pad(regL)} · ${headsOf('regs')[regL]} HEADS`, L: regL, at: ringTop(regL) },
      { key: 'alu', name: 'ALU', detail: `${range(aluL)} · ${fmt(aluN)} UNITS`, L: aluL[0], at: discTop(peak) },
      { key: 'memory', name: 'MEMORY', detail: `${range(d.ram.layers)} · ${d.ram.heads} RAM HEADS`, L: d.ram.layers[0], at: ringTop(14) },
      { key: 'output', name: 'OUTPUT', detail: `${pad(outL)} · ${fmt(unitsOf('output')[outL])} UNITS`, L: outL, at: discTop(outL) },
    ];
  }

  /** values for the caption templates */
  values() {
    const d = this.data, fb = d.framebuffer, fmt = (n) => n.toLocaleString('en-US');
    return {
      LAYERS: String(d.stats.layers), HEADS: fmt(d.stats.heads), UNITS: fmt(d.stats.ffn_units),
      FBBYTES: fmt(fb.bytes), FBHEADS: String(fb.heads.length), FBLAYER: String(fb.heads[0].layer),
    };
  }

  /** label anchors in output pixels at time t (s) of shot `shot`, with their opacity */
  labelsAt(t, shot) {
    if (shot !== 1) return [];
    const cam = this.pcam, c = TL.cameraAt(t, shot);
    cam.position.set(...c.p); cam.up.set(0, 1, 0); cam.lookAt(...c.q); cam.fov = c.fov; cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    const v = new THREE.Vector3();
    return this.labels.map((l) => {
      const ton = TL.passTime2(layerX(l.L));
      const a = ss(ton - 0.05, ton + 0.25, t) * (1 - ss(LABELS_OFF[0], LABELS_OFF[1], t));
      v.set(...l.at).project(cam);
      return { key: l.key, name: l.name, detail: l.detail, x: (v.x + 1) / 2 * W, y: (1 - v.y) / 2 * H, a };
    });
  }

  /** per-layer pulse: how recently the token passed each layer */
  #pulses(t) {
    const { P, rate } = TL.loopAt(t);
    const out = this.U.uPulse.value;
    for (let L = 0; L < NL; L++) {
      const s = LOOP_IN * (layerX(L) - X_IN) / (X_OUT - X_IN);
      if (P < s || rate <= 0) { out[L] = 0; continue; }
      const dt = (P - s - Math.floor(P - s)) / rate;
      out[L] = Math.exp(-dt / 0.28);
    }
    return { P, rate };
  }

  /** render at time t (s) in shot `shot`; (jx, jy) sub-pixel jitter in px; (lx, ly) lens sample in the unit disc */
  render(t, shot, jx = 0, jy = 0, lx = 0, ly = 0, tc = t) {
    const U = this.U;
    U.uT.value = t; U.uTc.value = tc;
    const { P, rate } = this.#pulses(t);
    // loop and token
    this.loopP.value = P;
    this.loopTau.value = clamp(rate * 0.10, 0.012, 0.6);
    const arcOn = shot === 0 ? 0 : ss(4.7, 6.0, t);
    this.arcMesh.material.uniforms.uBase.value = 0.10 + 0.45 * arcOn;
    this.axisMesh.material.uniforms.uBase.value = 0.16 + 0.25 * arcOn;
    this.loopHot.value = 2.2 / (1 + rate * 0.08);
    const tp = this.token.geometry.attributes.position;
    if (P >= 0) {
      const p = this.loopPoint(P - Math.floor(P));
      tp.setXYZ(0, ...p); tp.setXYZ(1, ...p);
    } else { tp.setXYZ(0, 0, -1000, 0); tp.setXYZ(1, 0, -1000, 0); }
    tp.needsUpdate = true;
    this.tokU.uGain.value = 1 / (1 + rate * 0.08);
    // layer 20: the rest goes dark as the camera arrives, the framebuffer's heads light up and fire
    // their bytes; by the lock only the screen is left
    const lock = TL.LOCK / TL.FPS;
    const mem = shot === 1 && t > TL.FLY_FROM;
    const off = mem ? ss(MEM.dim[0], MEM.dim[1], t) : 0, end = mem ? ss(MEM.fly[1], lock - 0.15, t) : 0;
    U.uFBGlow.value = mem ? ss(MEM.glow[0], MEM.glow[1], t) * (1 - 0.6 * ss(MEM.fly[0], MEM.fly[0] + 0.3, t)) * (1 - end) : 0;
    this.headSpan.forEach(([a, b], j) => U.uHeadFire.value.setComponent(j, mem ? ss(a - 0.08, a + 0.02, tc) * (1 - ss(b, b + 0.15, tc)) * (1 - end) : 0));
    for (let L = 0; L < NL; L++) U.uLDim.value[L] = L === this.fb.heads[0].layer ? (1 - 0.35 * off) * (1 - end) : (1 - 0.93 * off) * (1 - end);
    U.uDim.value = mem ? (1 - 0.85 * off) * (1 - end) : 1;
    this.tokU.uGain.value *= mem ? 1 - off : 1;
    this.mem.visible = mem;
    this.screenMesh.visible = mem;
    this.memU.uOn.value = this.screenU.uOn.value = mem && t > MEM.glass[0] ? 1 : 0;
    this.screenU.uGlass.value = mem ? ss(MEM.glass[0], MEM.glass[1], t) : 0;
    this.dust.position.set(Math.sin(t * 0.21) * 0.15, t * 0.08, Math.cos(t * 0.17) * 0.12);
    // camera with a thin lens: shift the eye on the lens disc, shear the frustum back so the focus plane stays put
    const c = TL.cameraAt(t, shot);
    const cam = this.camera;
    cam.fov = c.fov; cam.up.set(0, 1, 0);
    cam.position.set(...c.p); cam.lookAt(...c.q); cam.updateMatrixWorld();
    const fd = Math.hypot(c.q[0] - c.p[0], c.q[1] - c.p[1], c.q[2] - c.p[2]);
    const fpx = (H / 2) / Math.tan(c.fov / 2 * Math.PI / 180);
    const e = cam.matrixWorld.elements;
    const ox = lx * c.ap, oy = ly * c.ap;
    cam.position.x += e[0] * ox + e[4] * oy; cam.position.y += e[1] * ox + e[5] * oy; cam.position.z += e[2] * ox + e[6] * oy;
    cam.updateMatrixWorld();
    cam.setViewOffset(W, H, jx + ox * fpx / fd, jy - oy * fpx / fd, W, H);
    cam.updateProjectionMatrix();
    U.uFpx.value = fpx; U.uFd.value = fd; U.uAp.value = c.ap;
    this.bloom.strength = 0.5 * (1 - 0.3 * ss(MEM.fly[0] - 0.2, MEM.fly[0], t)) * (1 - ss(lock - 0.45, lock - 0.08, t));
    this.composer.render();
    return this.composer.readBuffer.texture;
  }
}

export const LABELS_OFF = [5.0, 5.45];
