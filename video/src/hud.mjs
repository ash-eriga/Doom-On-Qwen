// Everything drawn in 2D on top of the picture: letterbox, captions, the token HUD, the title
// slam, the slow-motion tag, the gib wipe and the end card. draw() is a pure function of
// (n, u): n = integer output frame (decides WHICH game frame / token value), u = sub-frame time
// in frames (only moves things, for motion blur).
import * as TL from './timeline.mjs';

const { W, H, FPS } = TL;
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const ss = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const outExpo = (x) => (x >= 1 ? 1 : 1 - Math.pow(2, -10 * clamp(x)));
const outCubic = (x) => 1 - Math.pow(1 - clamp(x), 3);
const hash = TL.hash1;
const hash2 = (x, y) => hash(x * 57.13 + y * 311.7 + 0.37);
function vnoise(x, y) {
  const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  return lerp(lerp(hash2(xi, yi), hash2(xi + 1, yi), u), lerp(hash2(xi, yi + 1), hash2(xi + 1, yi + 1), u), v);
}
const fbm = (x, y) => 0.6 * vnoise(x / 7, y / 7) + 0.3 * vnoise(x / 3.2, y / 3.2) + 0.1 * vnoise(x / 1.5, y / 1.5);

const AMBER = '#ff9a3c', BONE = '#efe9e1', RED = '#e3200f';
const DISPLAY = '"Archivo Variable"', MONO = '"JetBrains Mono"';

export const WINDOW = { x: 240, y: 90, w: 1440, h: 900 };

function font(ctx, weight, size, family, stretch = 'normal') {
  ctx.font = `${weight} ${size}px ${family}`;
  ctx.fontStretch = stretch;
}
function spaced(ctx, text, x, y, tracking, align = 'left') {
  // canvas letterSpacing is supported in Chromium; keep alignment exact by measuring
  ctx.letterSpacing = `${tracking}px`;
  const w = ctx.measureText(text).width - tracking;
  const x0 = align === 'center' ? x - w / 2 : align === 'right' ? x - w : x;
  ctx.textAlign = 'left';
  ctx.fillText(text, x0, y);
  ctx.letterSpacing = '0px';
  return w;
}

// ---------------------------------------------------------------- blood + logo grid (8 px cells)
const CELL = 8, CW = W / CELL, CH = H / CELL;
const LOGO_Y = 21;

export class Hud {
  /** tokens: frame-tokens.csv; values: the opener captions' {FIELDS}, from the network data */
  constructor(tokens, values = {}, fb = null) {
    this.tok = tokens;
    this.values = values;
    this.fb = fb;          // scene-e1m5.json "framebuffer": addr, bytes
    this.cv = document.createElement('canvas'); this.cv.width = W; this.cv.height = H;
    this.ctx = this.cv.getContext('2d', { willReadFrequently: true });
    this.blood = document.createElement('canvas'); this.blood.width = CW; this.blood.height = CH;
    this.bctx = this.blood.getContext('2d', { willReadFrequently: true });
    this.bimg = this.bctx.createImageData(CW, CH);
    this.#buildLogo();
    this.#buildBlood();
  }

  #buildLogo() {
    const c = document.createElement('canvas'); c.width = CW; c.height = CH;
    const g = c.getContext('2d', { willReadFrequently: true }); g.fillStyle = '#fff'; g.font = '40px "Press Start 2P"'; g.textBaseline = 'top'; g.textAlign = 'center';
    g.fillText('DOOM', CW / 2, LOGO_Y);
    const d = g.getImageData(0, 0, CW, CH).data;
    this.mask = new Uint8Array(CW * CH);
    let y0 = CH, y1 = 0;
    for (let i = 0; i < CW * CH; i++) if (d[i * 4 + 3] > 128) { this.mask[i] = 1; const y = (i / CW) | 0; y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    this.logoY0 = y0; this.logoY1 = y1;
    // drips hang from bottom edges of the letters
    const edges = [];
    for (let y = 0; y < CH - 1; y++) for (let x = 0; x < CW; x++)
      if (this.mask[y * CW + x] && !this.mask[(y + 1) * CW + x]) edges.push({ x, y: y + 1 });
    this.drips = [];
    for (const e of edges) {
      if ((e.x & 1) || hash2(e.x, e.y) > 0.36) continue;
      const k = this.drips.length;
      this.drips.push({ x: e.x, y0: e.y, L: 3 + Math.floor(hash(k * 3.1) * 11), v: 7 + hash(k * 5.3) * 10,
        t0: 0.55 + hash(k * 7.7) * 0.9, w: hash(k * 9.1) < 0.45 ? 2 : 1 });
    }
  }

  #buildBlood() {
    // splatter particles from the burst origin (deterministic)
    this.part = Array.from({ length: 900 }, (_, i) => {
      const a = hash(i * 1.31) * Math.PI * 2, h = hash(i * 7.7);
      return { a, sp: 900 + 4200 * h * h, size: 1 + Math.floor(hash(i * 3.3) * 2.6), t0: hash(i * 5.5) * 0.10, g: 1600 + 1400 * hash(i * 9.1), hi: hash(i * 2.9) };
    });
  }

  /** where the gameplay sits at sub-frame time u (frames); scale in px per game pixel */
  static layout(u) {
    const base = { s: 9, cx: 0.5, cy: 0.42, sx: WINDOW.x + 0.5 * WINDOW.w, sy: WINDOW.y + 0.42 * WINDOW.h };
    const full = { s: 13.2, sx: W / 2, sy: H / 2 + 12 };
    const S0 = TL.SLOWMO.start, S1 = TL.SLOWMO.end;
    const pushIn = ss(S0 - 10, S0 + 12, u);   // no pull-out: the blood takes the picture
    let k = pushIn;
    let s = lerp(base.s, full.s, k) + 1.0 * ss(S0 + 12, S1, u) * k;   // slow drift in while held
    // kill punch (frame 105 arrives at output frame startOf(105))
    const kf = TL.startOf(105);
    const dk = u - kf;
    if (dk >= 0) s += 2.2 * Math.exp(-dk / 5) * k;
    const sx = lerp(base.sx, full.sx, k), sy = lerp(base.sy, full.sy, k);
    const w = 160 * s, h = 100 * s;
    // shakes: title slam and the kill
    let shx = 0, shy = 0;
    const shake = (t0, amp, decay, span = 8 * decay) => { const d = u - t0; if (d < 0 || d > span) return; const e = amp * Math.exp(-d / decay);
      shx += e * Math.sin(d * 2.1 + 1.3); shy += e * Math.cos(d * 2.7 + 0.4); };
    shake(TL.SLAM, 9, 3.5, 20); shake(kf, 16, 5);
    if (k === 0) return { ...WINDOW, s: 9, k: 0, shx, shy };   // exact 9x window, no float drift
    return { x: sx - base.cx * w, y: sy - base.cy * h, w, h, s, k, shx, shy };
  }

  // ---------------------------------------------------------------- draw one sub-frame
  draw(n, u, lay, labels = [], quad = null) {
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.textBaseline = 'alphabetic';
    if (labels.length) this.#labels(labels);
    if (u < TL.LOCK + 12) this.#opener(u);
    if (quad) this.#stream(n, u, quad, lay);
    if (n >= TL.LOCK && n < TL.GAME_END) this.#game(n, u, lay);
    if (n >= TL.TITLE.start && n < TL.TITLE.end + 2) this.#title(u);
    if (n >= TL.BLOOD.start) this.#bloodAndEnd(n, u);
  }

  // letterbox + opener captions
  #opener(u) {
    const ctx = this.ctx, t = u / FPS;
    const fade = 1 - ss(0, 14, u);
    if (fade > 0) { ctx.fillStyle = `rgba(0,0,0,${fade})`; ctx.fillRect(0, 0, W, H); }
    const bar = 138 * (1 - ss(TL.LETTERBOX_OPEN[0], TL.LETTERBOX_OPEN[1], t));
    if (bar > 0.5) { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, bar); ctx.fillRect(0, H - bar, W, bar); }
    // a dark scrim under the captions while the network fills the frame; it leaves with the last caption
    const capEnd = TL.OPEN_CAPTIONS[TL.OPEN_CAPTIONS.length - 1].b;
    const scrim = 1 - ss(capEnd, capEnd + 10, u);
    if (scrim > 0) {
      const g = ctx.createLinearGradient(0, 600, 0, H - 120);
      g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(1, `rgba(0,0,0,${0.6 * scrim})`);
      ctx.fillStyle = g; ctx.fillRect(0, 600, W, H - 600);
    }
    for (const c of TL.OPEN_CAPTIONS) this.#caption(c, u, { x: 132, y: 862, size: 64, kick: 20, gap: 24 });
  }

  /** callouts on the network (shot 2): one row under the top bar, leaders down to the 3D anchors */
  #labels(labels) {
    const ctx = this.ctx;
    const NAME = 37, DET = 20, ROW = 218, GAP = 28, M = 72;
    font(ctx, 850, NAME, DISPLAY, 'expanded');
    const wN = labels.map((l) => ctx.measureText(l.name).width + NAME * 0.02 * l.name.length);
    font(ctx, 600, DET, MONO);
    const wD = labels.map((l) => { ctx.letterSpacing = `${DET * 0.12}px`; const w = ctx.measureText(l.detail).width; ctx.letterSpacing = '0px'; return w; });
    const wid = labels.map((_, i) => Math.max(wN[i], wD[i]));
    // place each label at its anchor's x, then push right / pull left so none overlap
    const order = labels.map((_, i) => i).sort((a, b) => labels[a].x - labels[b].x);
    const x = []; let edge = M;
    for (const i of order) { x[i] = Math.max(labels[i].x - 18, edge); edge = x[i] + wid[i] + GAP; }
    let right = W - M;
    for (let j = order.length - 1; j >= 0; j--) { const i = order[j]; x[i] = Math.min(x[i], right - wid[i]); right = x[i] - GAP; }
    labels.forEach((l, i) => {
      if (l.a <= 0) return;
      ctx.save();
      ctx.globalAlpha = l.a;
      const lx = x[i] + 2, ly = ROW + 16;
      // leader: from under the text, down to the anchor, with a dot there
      const k = outCubic(l.a);
      ctx.strokeStyle = 'rgba(255,154,60,0.75)'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(lx, ly);
      const ex = lx + (l.x - lx) * k, ey = ly + (l.y - 10 - ly) * k;
      ctx.lineTo(lx, ly + 12); ctx.lineTo(ex, Math.max(ly + 12, ey)); ctx.stroke();
      ctx.fillStyle = AMBER;
      ctx.beginPath(); ctx.arc(l.x, l.y, 5 * k, 0, Math.PI * 2); ctx.fill();
      ctx.shadowColor = 'rgba(0,0,0,0.9)'; ctx.shadowBlur = 14;
      font(ctx, 850, NAME, DISPLAY, 'expanded');
      ctx.fillStyle = BONE;
      spaced(ctx, l.name, x[i], ROW - DET - 12, NAME * 0.02);
      font(ctx, 600, DET, MONO);
      ctx.fillStyle = AMBER;
      spaced(ctx, l.detail, x[i], ROW, DET * 0.12);
      ctx.restore();
    });
  }

  /** layer 20 -> the lock: brackets ride the 3D screen's corners (they land on the HUD's), and a
   *  readout counts the framebuffer bytes that have landed and the address of the last one */
  #stream(n, u, quad, lay) {
    const ctx = this.ctx, F = TL.FPS;
    const a = ss(TL.MEM.glass[0] * F, TL.MEM.glass[1] * F + 3, u);
    if (a <= 0) return;
    const grow = outExpo((u - TL.MEM.glass[0] * F) / 14);
    const unit = (p, q) => { const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1; return [dx / l, dy / l]; };
    ctx.save();
    ctx.translate(lay.shx, lay.shy);   // the slam's shake moves the 3D layer too
    ctx.globalAlpha = a;
    // hairline 3.5 px out, corner brackets 8 px out, 22 px long (as the gameplay HUD draws them at the lock)
    const out = (i, d) => { const p = quad[i], u1 = unit(p, quad[(i + 1) % 4]), u2 = unit(p, quad[(i + 3) % 4]);
      return [[p[0] - d * (u1[0] + u2[0]), p[1] - d * (u1[1] + u2[1])], u1, u2]; };
    ctx.strokeStyle = 'rgba(255,154,60,0.16)'; ctx.lineWidth = 1;
    ctx.beginPath(); for (let i = 0; i < 4; i++) { const [p] = out(i, 3.5); i ? ctx.lineTo(...p) : ctx.moveTo(...p); } ctx.closePath(); ctx.stroke();
    ctx.strokeStyle = AMBER; ctx.lineWidth = 2;
    ctx.beginPath();
    const L = 22 * grow;
    for (let i = 0; i < 4; i++) {
      const [p, u1, u2] = out(i, 8);
      ctx.moveTo(p[0] + u2[0] * L, p[1] + u2[1] * L); ctx.lineTo(...p); ctx.lineTo(p[0] + u1[0] * L, p[1] + u1[1] * L);
    }
    ctx.stroke();
    // readout: crisp values from the integer frame (they never blend), positions follow the screen
    const ra = ss(TL.MEM.fly[0] * F - 3, TL.MEM.fly[0] * F + 5, u) * (1 - ss(TL.LOCK - 9, TL.LOCK - 3, u));
    if (ra > 0 && this.fb) {
      const N = this.fb.bytes, k = TL.bytesLanded(n / F, N);
      const addr = '0x' + (this.fb.addr + Math.max(k, 1) - 1).toString(16).toUpperCase().padStart(8, '0');
      ctx.globalAlpha = a * ra;
      ctx.shadowColor = 'rgba(0,0,0,0.85)'; ctx.shadowBlur = 12;
      const [tl, tr] = [quad[0], quad[1]];
      font(ctx, 600, 15, MONO); ctx.fillStyle = AMBER;
      spaced(ctx, 'FRAMEBUFFER BYTES ON SCREEN', tl[0], tl[1] - 62, 2.4);
      spaced(ctx, 'ADDRESS', tr[0], tr[1] - 62, 2.4, 'right');
      font(ctx, 700, 44, MONO);
      const kt = TL.fmt(k), wk = ctx.measureText(kt).width;
      ctx.fillStyle = BONE; ctx.textAlign = 'left'; ctx.fillText(kt, tl[0], tl[1] - 16);
      ctx.fillStyle = 'rgba(239,233,225,0.38)'; ctx.fillText(' / ' + TL.fmt(N), tl[0] + wk, tl[1] - 16);
      ctx.fillStyle = BONE; ctx.textAlign = 'right'; ctx.fillText(addr, tr[0], tr[1] - 16);
      ctx.textAlign = 'left';
    }
    ctx.restore();
  }

  #caption(c0, u, o) {
    if (u < c0.a - 1 || u > c0.b + 12) return;
    const fill = (s) => s.replace(/\{(\w+)\}/g, (m, k) => { if (!(k in this.values)) throw new Error(`no value for {${k}}`); return this.values[k]; });
    const c = { ...c0, kicker: fill(c0.kicker), text: fill(c0.text) };
    const ctx = this.ctx;
    const tin = (u - c.a) / 12, tout = (u - c.b) / 9;
    const a = clamp(tin * 2) * (1 - clamp(tout));
    if (a <= 0) return;
    const rise = (1 - outExpo(tin)) * 18 - outCubic(clamp(tout)) * 10;
    ctx.save();
    ctx.globalAlpha = a;
    // kicker with a short rule
    font(ctx, 700, o.kick, MONO);
    ctx.fillStyle = AMBER;
    const kw = outExpo(tin * 1.3);
    ctx.fillRect(o.x, o.y - o.size - o.gap - o.kick * 0.36 + rise, 26 * kw, 2);
    spaced(ctx, c.kicker, o.x + 38, o.y - o.size - o.gap + rise, o.kick * 0.18);
    // headline, revealed by a wipe
    font(ctx, 850, o.size, DISPLAY, 'expanded');
    const tw = ctx.measureText(c.text).width + 40;
    ctx.beginPath(); ctx.rect(o.x - 8, o.y - o.size * 1.2 + rise, tw * outExpo(tin * 0.9) + 8, o.size * 1.6); ctx.clip();
    ctx.shadowColor = 'rgba(0,0,0,0.85)'; ctx.shadowBlur = 24;
    ctx.fillStyle = BONE;
    spaced(ctx, c.text, o.x, o.y + rise, o.size * 0.01);
    ctx.restore();
  }

  #counterValue(n, u) {
    const f = TL.gameFrameAt(n);
    const s = TL.SCHEDULE.find((x) => x.f === f);
    const v1 = this.tok.since[f], v0 = f > 2 ? this.tok.since[f - 1] : v1;
    const k = (u - s.start);                   // flashes when a new frame lands; the value itself never rolls
    return { f, v: v1, flash: f > 2 && k >= 0 && k < 3 ? 1 - k / 3 : 0 };
  }

  #game(n, u, lay) {
    const ctx = this.ctx;
    // build-in: the brackets are already there (they rode the 3D screen in); then the top strip wipes
    // in, the tokens-per-frame bars sweep in left to right, and the captions follow
    const hudA = ss(TL.HUD_IN.top[0], TL.HUD_IN.top[1], u);
    const sweep = clamp((u - TL.HUD_IN.bars[0]) / (TL.HUD_IN.bars[1] - TL.HUD_IN.bars[0]));
    const strip = hudA * (1 - lay.k);        // strips leave while the slow-mo goes full-bleed
    const brA = 1 - lay.k;
    const { f, v, flash } = this.#counterValue(n, u);
    ctx.save();   // outer: at rest the HUD never touches the picture (text glows would tint gameplay pixels)
    if (lay.k === 0) { ctx.beginPath(); ctx.rect(-64, -64, W + 128, H + 128); ctx.rect(lay.x + lay.shx, lay.y + lay.shy, lay.w, lay.h); ctx.clip('evenodd'); }
    ctx.save();
    ctx.translate(lay.shx, lay.shy);
    // frame corners + hairline around the window
    if (brA > 0.01) {
      ctx.globalAlpha = brA;
      ctx.strokeStyle = 'rgba(255,154,60,0.16)'; ctx.lineWidth = 1;
      ctx.strokeRect(lay.x - 3.5, lay.y - 3.5, lay.w + 7, lay.h + 7);
      ctx.strokeStyle = AMBER; ctx.lineWidth = 2;
      const L = 22, X0 = lay.x - 8, Y0 = lay.y - 8, X1 = lay.x + lay.w + 8, Y1 = lay.y + lay.h + 8;
      ctx.beginPath();
      ctx.moveTo(X0, Y0 + L); ctx.lineTo(X0, Y0); ctx.lineTo(X0 + L, Y0);
      ctx.moveTo(X1 - L, Y0); ctx.lineTo(X1, Y0); ctx.lineTo(X1, Y0 + L);
      ctx.moveTo(X0, Y1 - L); ctx.lineTo(X0, Y1); ctx.lineTo(X0 + L, Y1);
      ctx.moveTo(X1 - L, Y1); ctx.lineTo(X1, Y1); ctx.lineTo(X1, Y1 - L);
      ctx.stroke();
    }
    ctx.restore();

    // ---- top strip: tokens (left), tokens/frame bars (centre), frame (right)
    ctx.save();
    const top = 0;
    const counterOver = lay.k;   // in full-bleed the counter floats over the picture
    ctx.globalAlpha = hudA;
    if (counterOver > 0.01) {
      const gr = ctx.createLinearGradient(0, 0, 0, 150);
      gr.addColorStop(0, `rgba(0,0,0,${0.7 * counterOver})`); gr.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = gr; ctx.fillRect(0, 0, W, 150);
    }
    const lx = lerp(WINDOW.x, 72, counterOver), rx = lerp(WINDOW.x + WINDOW.w, W - 72, counterOver), ly = lerp(30, 52, counterOver);
    if (hudA < 1) {   // the counters wipe in from the window's outer corners
      const kw = outExpo(hudA);
      ctx.beginPath(); ctx.rect(lx - 12, 0, 560 * kw, 150); ctx.rect(rx + 12 - 460 * kw, 0, 460 * kw, 150); ctx.clip();
    }
    font(ctx, 600, 15, MONO); ctx.fillStyle = AMBER;
    spaced(ctx, 'TOKENS SINCE FRAME 1', lx, top + ly - 2, 2.4);
    spaced(ctx, 'FRAME', rx, top + ly - 2, 2.4, 'right');
    font(ctx, 700, 44, MONO);
    ctx.fillStyle = `rgb(${239 + 16 * flash},${233 - 60 * flash},${225 - 150 * flash})`;
    ctx.shadowColor = `rgba(255,120,30,${0.3 + 0.4 * flash})`; ctx.shadowBlur = 14 + 10 * flash;
    spaced(ctx, TL.fmt(v), lx, top + ly + 44, 0.5);
    const fs = String(f).padStart(3, '0');
    font(ctx, 700, 44, MONO);
    const wTot = ctx.measureText(' / 121').width;
    ctx.fillStyle = BONE; ctx.textAlign = 'right'; ctx.fillText(fs, rx - wTot, top + ly + 44);
    ctx.fillStyle = 'rgba(239,233,225,0.38)'; ctx.fillText(' / 121', rx, top + ly + 44);
    ctx.shadowBlur = 0;
    // slow-motion tag, under FRAME
    const sm = ss(TL.SLOWMO.start - 4, TL.SLOWMO.start + 2, u) * (1 - ss(TL.SLOWMO.end - 2, TL.SLOWMO.end + 6, u));
    if (sm > 0) {
      ctx.globalAlpha = hudA * sm;
      const y = top + ly + 80;
      font(ctx, 700, 15, MONO);
      ctx.fillStyle = RED;
      const blink = 0.55 + 0.45 * Math.cos((u - TL.SLOWMO.start + 475) * 0.35);   // same phase as the 21.3 s cut (slow motion began at 475)
      ctx.globalAlpha = hudA * sm * blink; ctx.beginPath(); ctx.arc(rx - 252, y - 5, 5, 0, Math.PI * 2); ctx.fill();
      ctx.globalAlpha = hudA * sm; ctx.fillStyle = BONE;
      spaced(ctx, 'SLOW MOTION', rx, y, 3, 'right');
      font(ctx, 500, 12, MONO); ctx.fillStyle = 'rgba(239,233,225,0.6)';
      spaced(ctx, 'FRAMES HELD LONGER · NONE ADDED', rx, y + 20, 1.2, 'right');
    }
    // bars
    ctx.restore(); ctx.save();
    const barA = (1 - lay.k) * (sweep > 0 ? 1 : 0);
    if (barA > 0.01) {
      ctx.globalAlpha = barA * clamp(sweep * 4);
      const bx = 690, bw = 540, bb = 76, bh = 44, step = bw / 120;
      font(ctx, 600, 13, MONO); ctx.fillStyle = 'rgba(255,154,60,0.8)';
      spaced(ctx, 'TOKENS PER FRAME', bx, 22, 2.2);
      const mx = this.tok.max;
      for (let g = 2; g <= 121; g++) {
        const ga = clamp(sweep * 126 - (g - 2));   // each bar appears at full height (its true value), left to right
        if (ga <= 0) break;
        ctx.globalAlpha = barA * ga;
        const x = bx + (g - 2) * step, hgt = Math.max(1, bh * this.tok.per[g] / mx);
        if (g < f) ctx.fillStyle = 'rgba(255,154,60,0.55)';
        else if (g === f) ctx.fillStyle = '#fff';
        else ctx.fillStyle = 'rgba(255,255,255,0.07)';
        ctx.fillRect(x, bb - hgt, Math.max(1, step - 1.2), hgt);
      }
      ctx.globalAlpha = barA * clamp(sweep * 4);
      if (f >= this.tok.maxF) {
        const x = bx + (this.tok.maxF - 2) * step + step / 2;
        ctx.fillStyle = BONE; font(ctx, 600, 13, MONO);
        spaced(ctx, 'MAX ' + TL.fmt(this.tok.max) + ' (FRAME ' + this.tok.maxF + ')', x - 200, 22, 0.8);
        ctx.fillRect(x, 26, 1, 6);
      }
      font(ctx, 600, 15, MONO); ctx.fillStyle = BONE;
      const per = TL.fmt(this.tok.per[f]);
      spaced(ctx, per, bx + bw + 14, bb - 2, 0.5);
    }
    ctx.restore();

    // ---- bottom strip: captions
    ctx.save(); ctx.globalAlpha = strip;
    for (const c of TL.GAME_CAPTIONS) this.#caption(c, u, { x: WINDOW.x, y: 1056, size: 30, kick: 13, gap: 12 });
    ctx.restore();
    ctx.restore();   // outer clip
  }

  #title(u) {
    const ctx = this.ctx, d = u - TL.TITLE.start, out = ss(TL.TITLE.end - 7, TL.TITLE.end + 1, u);
    if (d < 0) return;
    ctx.save();
    // scrim over everything (an overlay; the game frame underneath is untouched)
    ctx.globalAlpha = 0.5 * (1 - out) * ss(-1, 2, d);
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H);
    const a = (1 - out);
    const slam = outExpo(d / 5);
    const sc = lerp(1.45, 1.0, slam) + 0.035 * clamp(d / 30) + 0.25 * outCubic(out);
    ctx.translate(W / 2, H / 2 + 20);
    ctx.scale(sc, sc);
    ctx.globalAlpha = a * clamp(d / 2.5);
    font(ctx, 800, 48, DISPLAY, 'expanded'); ctx.fillStyle = BONE;
    spaced(ctx, 'IT RUNS', 0, -128, 22, 'center');
    font(ctx, 900, 250, DISPLAY, 'expanded');
    ctx.shadowColor = 'rgba(255,40,10,0.65)'; ctx.shadowBlur = 60;
    ctx.fillStyle = RED;
    spaced(ctx, 'DOOM.', 0, 100, 6, 'center');
    ctx.shadowBlur = 0;
    ctx.restore();
  }

  // ---------------------------------------------------------------- gib wipe -> end card
  #bloodAndEnd(n, u) {
    const ctx = this.ctx;
    const tb = (u - TL.BLOOD.start) / FPS;           // s since burst
    const te = (u - TL.END.start) / FPS;             // s since end card
    const d = this.bimg.data; d.fill(0);
    const put = (x, y, r, g, b, a = 255) => { if (x < 0 || y < 0 || x >= CW || y >= CH) return; const i = (y * CW + x) * 4; d[i] = r; d[i + 1] = g; d[i + 2] = b; d[i + 3] = a; };
    const OX = CW / 2, OY = (WINDOW.y + 0.62 * WINDOW.h) / CELL;
    const drain = Math.max(0, te - 0.15);            // the field drains down, column by column
    for (let y = 0; y < CH; y++) for (let x = 0; x < CW; x++) {
      const dist = Math.hypot(x - OX, (y - OY) * 1.25) * CELL;
      const arrive = 0.05 + dist / 3000 + 0.2 * fbm(x, y);
      if (tb < arrive) continue;
      const colSpeed = 26 + 40 * hash(x * 0.37 + 4.1) + 30 * vnoise(x / 6, 3);      // cells/s
      const front = drain > 0 ? drain * drain * colSpeed * 3.2 + drain * colSpeed * 0.6 : -1; // rows drained from top
      if (y < front) continue;
      const nz = fbm(x * 1.7, y * 1.7 + tb * 2);
      const wet = clamp((tb - arrive) / 0.18);
      let r = 120 + 110 * nz, g = 4 + 10 * nz, b = 2 + 6 * nz;
      if (hash2(x, y) > 0.985) { r = 255; g = 90; b = 70; }
      const edge = front > 0 && y < front + 2 ? 1.35 : 1;
      put(x, y, Math.min(255, r * edge), g, b, Math.round(255 * wet));
    }
    // flying droplets (burst)
    if (tb < 0.9) for (const p of this.part) {
      const tt = tb - p.t0; if (tt <= 0) continue;
      const x = Math.round(OX + Math.cos(p.a) * p.sp * tt / CELL), y = Math.round(OY + (Math.sin(p.a) * p.sp * tt + 0.5 * p.g * tt * tt) / CELL);
      for (let k = 0; k < p.size; k++) for (let j = 0; j < p.size; j++) put(x + k, y + j, p.hi > 0.8 ? 255 : 200, p.hi > 0.8 ? 60 : 10, 8);
    }
    // logo: revealed as the field drains; blood-red, lit from the top
    if (te > -0.05) {
      const la = clamp((te + 0.05) / 0.25);
      for (let y = this.logoY0; y <= this.logoY1; y++) for (let x = 0; x < CW; x++) {
        if (!this.mask[y * CW + x]) continue;
        const k = (y - this.logoY0) / (this.logoY1 - this.logoY0 + 1);
        const nz = fbm(x * 2.1, y * 2.1);
        const r = 255 - 120 * k - 40 * nz, g = 40 - 30 * k, b = 18 - 12 * k;
        const hl = !this.mask[(y - 1) * CW + x] ? 1.25 : 1;
        put(x, y, Math.min(255, r * hl), Math.max(0, g * hl), Math.max(0, b), Math.round(255 * la));
      }
      // drips: grow, swell, let go
      for (const dr of this.drips) {
        const tt = te - dr.t0; if (tt <= 0) continue;
        const grow = Math.min(dr.L, tt * dr.v);
        for (let j = 0; j < grow; j++) for (let w = 0; w < dr.w; w++) put(dr.x + w, dr.y0 + j, 170 - j * 4, 8, 4);
        const tFall = dr.L / dr.v;
        if (tt > tFall) {
          const ft = tt - tFall, fy = dr.y0 + dr.L + Math.round(0.5 * 160 * ft * ft + 4 * ft);
          for (let w = 0; w < dr.w + 1; w++) for (let j = 0; j < 2; j++) put(dr.x + w - (dr.w > 1 ? 0 : 0), fy + j, 200, 14, 8);
        } else {
          for (let w = -1; w < dr.w + 1; w++) put(dr.x + w, dr.y0 + Math.floor(grow), 190, 12, 6);  // the bead
        }
      }
    }
    this.bctx.putImageData(this.bimg, 0, 0);
    ctx.save();
    // black behind the end card (comes up under the blood, so the game never shows through the drain)
    if (te > 0) { ctx.fillStyle = '#050304'; ctx.globalAlpha = 1; ctx.fillRect(0, 0, W, H); }
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = 1;
    if (te > 0) { ctx.shadowColor = 'rgba(255,30,10,0.45)'; ctx.shadowBlur = 40; }
    ctx.drawImage(this.blood, 0, 0, W, H);
    ctx.shadowBlur = 0;
    ctx.restore();
    if (te > 0) this.#endText(u);
  }

  #endText(u) {
    const ctx = this.ctx, d = u - TL.END.start;
    const y0 = (this.logoY1 + 1) * CELL + 64;
    const ys = { big: y0 + 40, mono: y0 + 104, dim: y0 + 150, url: H - 72 };
    for (const l of TL.END_LINES) {
      const tin = (d - l.a) / 14; if (tin <= 0) continue;
      const a = clamp(tin * 1.6), rise = (1 - outExpo(tin)) * 14;
      const text = l.text.replace('{TOTAL}', TL.fmt(this.tok.total));
      ctx.save(); ctx.globalAlpha = a;
      if (l.cls === 'big') { font(ctx, 800, 44, DISPLAY, 'expanded'); ctx.fillStyle = BONE; spaced(ctx, text, W / 2, ys.big + rise, 6, 'center'); }
      if (l.cls === 'mono') { font(ctx, 700, 27, MONO); ctx.fillStyle = AMBER; spaced(ctx, text, W / 2, ys.mono + rise, 2, 'center'); }
      if (l.cls === 'dim') { font(ctx, 500, 20, MONO); ctx.fillStyle = 'rgba(239,233,225,0.55)'; spaced(ctx, text, W / 2, ys.dim + rise, 2.4, 'center'); }
      if (l.cls === 'url') { font(ctx, 600, 24, MONO); ctx.fillStyle = 'rgba(239,233,225,0.8)'; spaced(ctx, text, W / 2, ys.url + rise, 1.5, 'center'); }
      ctx.restore();
    }
  }

  /** drop-detach times (s, absolute) for the audio */
  dripTimes() {
    return this.drips.map((d) => TL.END.start / FPS + d.t0 + d.L / d.v);
  }
}
