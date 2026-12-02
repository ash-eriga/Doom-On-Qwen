// Renders the teaser to PNG frames with headless Chromium (real GPU via ANGLE/Vulkan when present).
//   node render.mjs [--from N] [--to N] [--only a,b,c] [--out DIR]
// Writes DIR/f0000.png ... and build/render-log.json (per-frame game frame + "pure" flag, cues).
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { TOTAL } from './src/timeline.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');                    // repo root: serves run/ and reference/ too
const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, arr) => (v.startsWith('--') ? [...a, [v.slice(2), arr[i + 1]]] : a), []));
const out = path.resolve(here, args.out || 'build/frames');
const from = +(args.from ?? 0), to = +(args.to ?? TOTAL - 1);
const only = args.only ? args.only.split(',').map(Number) : null;
fs.mkdirSync(out, { recursive: true });

const MIME = { '.html': 'text/html', '.mjs': 'text/javascript', '.js': 'text/javascript', '.png': 'image/png', '.csv': 'text/csv', '.woff2': 'font/woff2', '.json': 'application/json' };
const server = http.createServer((req, res) => {
  const p = path.join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!p.startsWith(root) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[path.extname(p)] || 'application/octet-stream' });
  fs.createReadStream(p).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const port = server.address().port;

const browser = await chromium.launch({
  args: ['--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--enable-gpu', '--force-color-profile=srgb', '--disable-gpu-driver-bug-workarounds'],
});
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
page.on('console', (m) => console.log('[page]', m.text()));
let failed = false;
page.on('pageerror', (e) => { console.error('[pageerror]', e.message); failed = true; });
await page.goto(`http://127.0.0.1:${port}/video/src/index.html`);
await page.waitForFunction(() => typeof window.setup === 'function');
const info = await page.evaluate(() => window.setup());
if (failed) process.exit(1);
console.log('setup ok:', JSON.stringify(info.tokens), 'renderer', await page.evaluate(() => {
  const gl = document.getElementById('c').getContext('webgl2'); const d = gl.getExtension('WEBGL_debug_renderer_info'); return gl.getParameter(d.UNMASKED_RENDERER_WEBGL);
}));

const logPath = path.join(here, 'build', 'render-log.json');
const log = fs.existsSync(logPath) ? JSON.parse(fs.readFileSync(logPath, 'utf8')) : { frames: {} };
log.info = info;
const list = only || Array.from({ length: to - from + 1 }, (_, i) => from + i);
const t0 = Date.now();
for (const n of list) {
  const r = await page.evaluate((n) => window.renderFrame(n), n);
  if (failed) process.exit(1);
  await page.locator('#c').screenshot({ path: path.join(out, `f${String(n).padStart(4, '0')}.png`) });
  log.frames[n] = r;
  if (n % 30 === 0) console.log('frame', n, ((Date.now() - t0) / 1000).toFixed(1) + 's');
}
fs.writeFileSync(logPath, JSON.stringify(log));
await browser.close();
server.close();
console.log(`rendered ${list.length} frames in ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${out}`);
