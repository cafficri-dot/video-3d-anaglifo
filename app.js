// Conversione 2D -> anaglifo rosso-ciano, tutta nel browser.
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const MB = 'https://cdn.jsdelivr.net/npm/mediabunny@1.66.8/dist/bundles/mediabunny.min.mjs';
const MODEL = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/';
const $ = id => document.getElementById(id);
const num = (x, d = 1) => x.toLocaleString('it-IT', { maximumFractionDigits: d });
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const clean = e => e?.message || String(e);

let mb, ort, engine, enginePromise, clip, rotation = 0, preview, busy = false, stopped = false, resultUrl, saved = true, loadId = 0;

function status(text, p) { $('status').textContent = text; $('bar').hidden = p === undefined; if (p !== undefined) $('bar').value = p; }
function fail(text) { $('err').textContent = text; $('err').hidden = !text; }

/* ---------- accelerazione ---------- */
const forceCpu = new URLSearchParams(location.search).has('cpu'); // ?cpu: prova senza scheda grafica
const adapterReady = forceCpu ? Promise.resolve(null) : (navigator.gpu?.requestAdapter() ?? Promise.resolve(null)).catch(() => null);
// Senza scheda grafica servono più core: il service worker li sblocca, con un solo ricaricamento iniziale.
const coresReady = adapterReady.then(async a => {
  if (a || self.crossOriginIsolated || !navigator.serviceWorker) return;
  try {
    if (sessionStorage.getItem('core')) return;
    await navigator.serviceWorker.register('sw.js'); await navigator.serviceWorker.ready;
    sessionStorage.setItem('core', '1');
    if (!clip && !loadId) { location.reload(); await new Promise(() => {}); }
  } catch (e) { console.warn('Un solo core disponibile:', e); }
});
const fast = () => document.querySelector('[name=mode]:checked').value === 'fast';
let modeChosen = false;

/* ---------- modello di profondità ---------- */
async function getModel(name, size) {
  const url = MODEL + name;
  let cache; try { cache = await caches.open('modello-profondita'); } catch {}
  const hit = await cache?.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const r = await fetch(url);
  if (!r.ok) throw new Error(`download del modello non riuscito (${r.status})`);
  const out = new Uint8Array(size), rd = r.body.getReader(); let n = 0;
  for (;;) {
    const { done, value } = await rd.read(); if (done) break;
    if (n + value.length > size) throw new Error('il modello scaricato ha una dimensione inattesa');
    out.set(value, n); n += value.length;
    status(`Scarico il modello: ${num(n / 1e6, 0)} di ${num(size / 1e6, 0)} MB`, n / size);
  }
  if (n !== size) throw new Error('download del modello interrotto');
  try { await cache?.put(url, new Response(out)); } catch {}
  return out;
}
async function makeEngine() {
  await coresReady;
  const load = async (threads, tag = '') => { // un nuovo tag crea un motore da zero
    ort = await import(ORT + 'ort.webgpu.bundle.min.mjs' + tag);
    ort.env.wasm.wasmPaths = ORT; ort.env.wasm.numThreads = threads;
  };
  const cores = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  await load(cores);
  const adapter = await adapterReady;
  const tries = [];
  if (adapter?.features.has('shader-f16')) tries.push(['webgpu', 'model_fp16.onnx', 49642442, 518, 392, cores]);
  else if (adapter) tries.push(['webgpu', 'model.onnx', 99060839, 518, 392, cores]);
  tries.push(['wasm', 'model_quantized.onnx', 27258801, 392, 280, cores]);
  if (cores > 1) tries.push(['wasm', 'model_quantized.onnx', 27258801, 392, 280, 1]);
  let last;
  for (const [ep, file, size, high, low, threads] of tries) {
    try {
      if (threads !== cores) await load(threads, '?solo');
      const bytes = await getModel(file, size);
      status('Preparo il modello…');
      const s = await ort.InferenceSession.create(bytes, { executionProviders: [ep] });
      const e = { s, ep, high, low, threads, half: s.inputMetadata?.[0]?.type === 'float16' };
      const t = await infer(e, new Float32Array(3 * 70 * 70).fill(.3), 70, 70);
      if (!t.data.every(Number.isFinite)) throw new Error('risultato non valido');
      return e;
    } catch (e) { last = e; console.warn('Motore non disponibile:', ep, e); }
  }
  throw last;
}
const getEngine = () => enginePromise ??= makeEngine().then(e => engine = e).catch(e => { enginePromise = null; throw e; });

function halfToFloat(u) {
  return Float32Array.from(u, h => { const s = h & 32768 ? -1 : 1, e = h >> 10 & 31, m = h & 1023; return e === 0 ? s * m * 2 ** -24 : e === 31 ? NaN : s * (1 + m / 1024) * 2 ** (e - 15); });
}
async function infer(e, x, w, h) {
  const t = e.half ? new ort.Tensor('float16', new Float16Array(x), [1, 3, h, w]) : new ort.Tensor('float32', x, [1, 3, h, w]);
  const o = (await e.s.run({ [e.s.inputNames[0]]: t }))[e.s.outputNames[0]];
  const raw = await o.getData(), data = raw instanceof Uint16Array ? halfToFloat(raw) : Float32Array.from(raw);
  const d = o.dims; o.dispose?.(); t.dispose?.();
  return { data, w: d.at(-1), h: d.at(-2) };
}
const small = document.createElement('canvas'), sctx = small.getContext('2d', { willReadFrequently: true });
async function depthOf(canvas) {
  const k = (fast() ? engine.low : engine.high) / Math.max(canvas.width, canvas.height), r14 = v => Math.max(14, Math.round(v * k / 14) * 14);
  const w = r14(canvas.width), h = r14(canvas.height), n = w * h;
  if (small.width !== w || small.height !== h) { small.width = w; small.height = h; }
  sctx.imageSmoothingQuality = 'high'; sctx.drawImage(canvas, 0, 0, w, h);
  const p = sctx.getImageData(0, 0, w, h).data, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { x[i] = (p[4 * i] / 255 - .485) / .229; x[n + i] = (p[4 * i + 1] / 255 - .456) / .224; x[2 * n + i] = (p[4 * i + 2] / 255 - .406) / .225; }
  const thumb = new Float32Array(400); // miniatura 20x20 per riconoscere i cambi di scena
  for (let j = 0; j < 400; j++) thumb[j] = p[4 * (Math.floor((Math.floor(j / 20) + .5) * h / 20) * w + Math.floor((j % 20 + .5) * w / 20)) + 1];
  const d = await infer(engine, x, w, h), sorted = d.data.slice().sort();
  const lo = sorted[Math.floor(sorted.length * .01)], hi = Math.max(sorted[Math.floor(sorted.length * .99)], lo + 1.5);
  return { ...d, lo, hi, thumb };
}
// Miniatura in grigio, per misurare di quanto si sposta l'inquadratura.
const tiny = document.createElement('canvas'), tctx = tiny.getContext('2d', { willReadFrequently: true });
function grayOf(canvas) {
  const k = 96 / Math.max(canvas.width, canvas.height), w = Math.round(canvas.width * k), h = Math.round(canvas.height * k);
  if (tiny.width !== w || tiny.height !== h) { tiny.width = w; tiny.height = h; }
  tctx.drawImage(canvas, 0, 0, w, h);
  const p = tctx.getImageData(0, 0, w, h).data, g = new Float32Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = (p[4 * i] + 2 * p[4 * i + 1] + p[4 * i + 2]) / 4;
  return { g, w, h };
}
// Spostamento (in frazioni di immagine) che porta A su B, e differenza residua.
function motion(A, B, R = 10) {
  const { w, h } = A, N = 2 * R + 1, cost = new Float32Array(N * N); let best = 0;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    let sum = 0, n = 0;
    for (let y = Math.max(0, dy); y < Math.min(h, h + dy); y += 2) for (let x = Math.max(0, dx) + (y >> 1 & 1); x < Math.min(w, w + dx); x += 2) { sum += Math.abs(B.g[y * w + x] - A.g[(y - dy) * w + x - dx]); n++; }
    const i = (dy + R) * N + dx + R; cost[i] = sum / n + .02 * Math.hypot(dx, dy); if (cost[i] < cost[best]) best = i;
  }
  const bx = best % N, by = best / N | 0;
  const sub = (i, d, ok) => { if (!ok) return 0; const a = cost[i - d], c = cost[i + d], q = a + c - 2 * cost[i]; return q > 0 ? (a - c) / (2 * q) : 0; };
  return { x: (bx - R + sub(best, 1, bx > 0 && bx < N - 1)) / w, y: (by - R + sub(best, N, by > 0 && by < N - 1)) / h, err: cost[best] };
}
// Profondità di un fotogramma intermedio: le due stime vicine, spostate con l'inquadratura e mescolate.
function between(a, b, gray, t) {
  const { w, h } = a, ma = motion(a.gray, gray), mb2 = b && motion(b.gray, gray), out = new Float32Array(w * h);
  if (!b || mb2.err > 3 * ma.err + 12) t = 0; else if (ma.err > 3 * mb2.err + 12) t = 1; // cambio di scena
  const at = (m, k) => { const sx = Math.round(m.x * w), sy = Math.round(m.y * h); return (x, y) => k.data[Math.min(h - 1, Math.max(0, y - sy)) * w + Math.min(w - 1, Math.max(0, x - sx))]; };
  const fa = at(ma, a), fb = b && at(mb2, b);
  for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i++) out[i] = t === 0 ? fa(x, y) : t === 1 ? fb(x, y) : (1 - t) * fa(x, y) + t * fb(x, y);
  return { w, h, data: out };
}
// Scorre il video e restituisce ogni fotogramma con la sua profondità tra 0 e 1.
async function* depthFrames(step) {
  let lo, hi, thumb, avg = 6, key = null, wait = [], i = 0;
  const alpha = 1 - .88 ** step;
  for await (const f of sink(step + 2).canvases()) {
    if (stopped) return;
    const gray = step > 1 ? grayOf(f.canvas) : null;
    if (i++ % step) { wait.push({ f, gray }); continue; }
    const d = await depthOf(f.canvas);
    let diff = 0; if (thumb) { for (let j = 0; j < 400; j++) diff += Math.abs(d.thumb[j] - thumb[j]); diff /= 400; }
    if (!thumb || (diff > 25 && diff > 3 * avg)) { lo = d.lo; hi = d.hi; } else { avg += .15 * (diff - avg); lo += alpha * (d.lo - lo); hi += alpha * (d.hi - hi); }
    thumb = d.thumb;
    const next = { w: d.w, h: d.h, gray, data: d.data.map(v => (v - lo) / (hi - lo)) };
    for (let j = 0; j < wait.length; j++) yield [wait[j].f, between(key, next, wait[j].gray, (j + 1) / (wait.length + 1))];
    wait = []; key = next; yield [f, next];
  }
  for (const q of wait) yield [q.f, between(key, null, q.gray, 0)];
}
// Normalizza, allarga di un pixel i bordi vicini e sfuma, per ridurre le sbavature.
function depthMap(d, lo, hi) {
  const { w, h, data } = d, a = new Float32Array(w * h), b = new Float32Array(w * h), out = new Uint8Array(w * h);
  const pass = (src, dst, dx, f) => { for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = y * w + x, p = dx ? (x ? i - 1 : i) : (y ? i - w : i), q = dx ? (x < w - 1 ? i + 1 : i) : (y < h - 1 ? i + w : i);
    dst[i] = f(src[p], src[i], src[q]); } };
  for (let i = 0; i < a.length; i++) a[i] = Math.min(1, Math.max(0, (data[i] - lo) / (hi - lo)));
  const mx = (p, c, q) => Math.max(p, c, q), bl = (p, c, q) => .27 * p + .46 * c + .27 * q;
  pass(a, b, 1, mx); pass(b, a, 0, mx); pass(a, b, 1, bl); pass(b, a, 0, bl);
  for (let i = 0; i < a.length; i++) out[i] = a[i] * 255 + .5;
  return { w, h, out };
}

/* ---------- disegno anaglifo ---------- */
const view = $('view');
let gl, loc, texF, texD;
function initGL() {
  gl = view.getContext('webgl2', { preserveDrawingBuffer: true, alpha: false, antialias: false });
  if (!gl) throw new Error('questo browser non supporta WebGL 2');
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o; };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, `#version 300 es
out vec2 uv;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);uv=vec2(p.x,1.-p.y);gl_Position=vec4(p*2.-1.,0.,1.);}`));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float;in vec2 uv;out vec4 o;uniform sampler2D frame,depth;uniform float strength,swap,vivid;
void main(){float dx=(texture(depth,uv).r-.55)*strength*.5*swap;
vec3 l=texture(frame,uv-vec2(dx,0.)).rgb,r=texture(frame,uv+vec2(dx,0.)).rgb;
// colori fedeli: rosso da una vista, verde e blu dall'altra
if(vivid>.5){o=vec4(l.r,r.g,r.b,1.);return;}
// colori riposanti: matrici di Dubois, meno immagini doppie
o=vec4(dot(l,vec3(.437,.449,.164))+dot(r,vec3(-.011,-.032,-.007)),
dot(l,vec3(-.062,-.062,-.024))+dot(r,vec3(.377,.761,.009)),
dot(l,vec3(-.048,-.050,-.017))+dot(r,vec3(-.026,-.093,1.234)),1.);}`));
  gl.linkProgram(p); gl.useProgram(p);
  loc = n => gl.getUniformLocation(p, n);
  const tex = u => { const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + u); gl.bindTexture(gl.TEXTURE_2D, t);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t; };
  texF = tex(0); texD = tex(1); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.uniform1i(loc('frame'), 0); gl.uniform1i(loc('depth'), 1);
}
function draw(canvas, map, opt) {
  if (!gl) initGL();
  if (view.width !== canvas.width || view.height !== canvas.height) { view.width = canvas.width; view.height = canvas.height; }
  gl.viewport(0, 0, view.width, view.height);
  gl.activeTexture(gl.TEXTURE0); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  gl.activeTexture(gl.TEXTURE1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, map.w, map.h, 0, gl.RED, gl.UNSIGNED_BYTE, map.out);
  gl.uniform1f(loc('strength'), opt.strength); gl.uniform1f(loc('swap'), opt.swap ? -1 : 1); gl.uniform1f(loc('vivid'), opt.vivid ? 1 : 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
const options = () => ({ strength: +document.querySelector('[name=str]:checked').value, swap: $('swap').checked, vivid: document.querySelector('[name=col]:checked').value === 'vivid' });

/* ---------- video ---------- */
function outSize() { // lato lungo massimo 1920, dimensioni pari
  let [w, h] = rotation % 180 ? [clip.h, clip.w] : [clip.w, clip.h];
  const k = Math.min(1, 1920 / Math.max(w, h));
  return [Math.round(w * k / 2) * 2, Math.round(h * k / 2) * 2];
}
function sink(pool) { const [width, height] = outSize(); return new mb.CanvasSink(clip.v, { width, height, fit: 'fill', rotation: (clip.rot + rotation) % 360, poolSize: pool }); }

async function openFile(file) {
  if (!file || busy) return;
  const id = ++loadId;
  fail(''); $('go').disabled = true; preview = null; rotation = 0;
  try {
    mb ??= await import(MB);
    const input = new mb.Input({ formats: mb.ALL_FORMATS, source: new mb.BlobSource(file) });
    const v = await input.getPrimaryVideoTrack(), a = await input.getPrimaryAudioTrack();
    if (!v) throw new Error('nel file non c’è un video');
    if (!await v.canDecode()) throw new Error('questo browser non sa leggere il formato del video. Prova con Chrome o Edge aggiornati');
    const [w, h, rot, dur, start, st] = await Promise.all([v.getDisplayWidth(), v.getDisplayHeight(), v.getRotation(), v.computeDuration(), v.getFirstTimestamp(), v.computePacketStats(120)]);
    if (id !== loadId) return;
    clip = { file, v, a, w, h, rot, dur, start, fps: st.averagePacketRate || 30 };
  } catch (e) { if (id === loadId) fail(`Non riesco ad aprire il video: ${clean(e)}.`); return; }
  $('name').textContent = file.name;
  $('info').textContent = `${clip.w} × ${clip.h}, ${num(clip.dur - clip.start)} secondi${clip.a ? '' : ', senza audio'}`;
  $('time').min = clip.start; $('time').max = Math.max(clip.start, clip.dur - .05); $('time').value = clip.start + (clip.dur - clip.start) * .06;
  $('drop').hidden = true; $('work').hidden = false; showEditor();
  await refresh();
}
let refreshing = false, again = false;
async function refresh() { // anteprima di un fotogramma
  if (refreshing) { again = true; return; }
  refreshing = true; $('go').disabled = true;
  try {
    do {
      again = false; const c = clip, r = rotation;
      $('tlab').textContent = clock($('time').value - clip.start);
      if (!engine) status('Carico il modello…'); await getEngine();
      if (!modeChosen && (engine.ep === 'wasm' || matchMedia('(pointer: coarse)').matches)) document.querySelector('[value=fast]').checked = true;
      status('Preparo l’anteprima…');
      const f = await sink(0).getCanvas(+$('time').value); if (!f) throw new Error('fotogramma non leggibile');
      const t = performance.now(), d = await depthOf(f.canvas);
      if (c !== clip || r !== rotation) { again = true; continue; }
      engine.ms = performance.now() - t; preview = { canvas: f.canvas, map: depthMap(d, d.lo, d.hi) };
      draw(preview.canvas, preview.map, options());
    } while (again);
    status(engine.ep === 'wasm' ? 'Anteprima pronta. Qui la scheda grafica non è utilizzabile: la conversione sarà più lenta.' : 'Anteprima pronta. Guardala con gli occhialini.');
    $('go').disabled = false;
  } catch (e) { console.error(e); status(''); fail(`Anteprima non riuscita: ${clean(e)}.`); }
  refreshing = false;
}
function showEditor() {
  $('controls').hidden = false; view.hidden = false; $('result').hidden = true; $('result').pause();
  for (const i of ['save', 'edit', 'stop']) $(i).hidden = true; $('other').hidden = false;
  $('last').hidden = !resultUrl; // il video già pronto resta scaricabile
}

async function addAudio(output) { // copia l'audio originale; se il formato non entra in MP4 lo ricodifica
  if (!clip.a) return null;
  const codec = await clip.a.getCodec(), ok = new mb.Mp4OutputFormat().getSupportedCodecs();
  if (codec && ok.includes(codec)) {
    const src = new mb.EncodedAudioPacketSource(codec), cfg = await clip.a.getDecoderConfig(); output.addAudioTrack(src);
    return async () => { let meta = { decoderConfig: cfg }; for await (const p of new mb.EncodedPacketSink(clip.a).packets()) { if (stopped) return; if (p.timestamp < clip.start) continue; await src.add(p.clone({ timestamp: p.timestamp - clip.start }), meta); meta = undefined; } src.close(); };
  }
  if (await clip.a.canDecode() && await mb.canEncodeAudio('aac')) {
    const src = new mb.AudioSampleSource({ codec: 'aac', bitrate: 160000 }); output.addAudioTrack(src);
    return async () => { for await (const s of new mb.AudioSampleSink(clip.a).samples()) { if (!stopped && s.timestamp >= clip.start) { s.setTimestamp(s.timestamp - clip.start); await src.add(s); } s.close(); if (stopped) return; } src.close(); };
  }
  return false;
}
async function convert() {
  busy = true; stopped = false; fail(''); $('controls').hidden = true; $('other').hidden = true; $('stop').hidden = false; $('stop').disabled = false;
  const opt = options(), [w, h] = outSize(), total = clip.dur - clip.start, t0 = performance.now();
  let output, lock; try { lock = await navigator.wakeLock?.request('screen'); } catch {}
  try {
    const bitrate = Math.round(Math.max(2e6, w * h * Math.min(clip.fps, 60) * .16));
    const codec = await mb.canEncodeVideo('avc', { width: w, height: h, bitrate }) ? 'avc' : null;
    if (!codec) throw new Error('questo browser non sa creare video H.264. Prova con Chrome o Edge aggiornati');
    output = new mb.Output({ format: new mb.Mp4OutputFormat({ fastStart: 'in-memory' }), target: new mb.BufferTarget() });
    if (view.width !== w || view.height !== h) { view.width = w; view.height = h; }
    const video = new mb.CanvasSource(view, { codec, bitrate, keyFrameInterval: 2 });
    output.addVideoTrack(video);
    const audio = await addAudio(output);
    await output.start();
    const audioJob = audio ? audio() : Promise.resolve(); audioJob.catch(() => {});
    let n = 0; const step = fast() ? Math.max(2, Math.min(6, Math.round(clip.fps / 10))) : 1;
    for await (const [f, d] of depthFrames(step)) {
      if (stopped) break;
      draw(f.canvas, depthMap(d, 0, 1), opt);
      await video.add(Math.max(0, f.timestamp - clip.start), f.duration);
      n++;
      const p = Math.min(1, (f.timestamp + f.duration - clip.start) / total), el = (performance.now() - t0) / 1000;
      status(`${Math.floor(p * 100)}% convertito${n > 8 ? `, mancano circa ${clock(el / p * (1 - p))}` : ''}`, p);
      if (engine.ep === 'wasm') await new Promise(r => setTimeout(r));
    }
    if (stopped) { await output.cancel(); showEditor(); status('Conversione annullata.'); if (preview) draw(preview.canvas, preview.map, options()); return; }
    video.close(); await audioJob; status('Salvo il video…', 1); await output.finalize();
    const blob = new Blob([output.target.buffer], { type: 'video/mp4' });
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    resultUrl = URL.createObjectURL(blob); saved = false;
    $('result').src = resultUrl; $('result').hidden = false; view.hidden = true;
    $('save').href = resultUrl; $('save').download = clip.file.name.replace(/\.[^.]+$/, '') + '_3D.mp4';
    $('lastlink').href = resultUrl; $('lastlink').download = $('lastname').textContent = $('save').download; $('last').hidden = true;
    $('save').hidden = $('edit').hidden = $('other').hidden = false; $('stop').hidden = true;
    status(`Video pronto: ${num(blob.size / 1e6)} MB, creato in ${clock((performance.now() - t0) / 1000)}.${audio === false ? ' L’audio non è stato copiato: formato non supportato.' : ''}`);
    console.info('conversione', JSON.stringify({ n, w, h, ep: engine.ep, threads: engine.threads, step, s: (performance.now() - t0) / 1000 }));
  } catch (e) {
    console.error(e); stopped = true; try { await output?.cancel(); } catch {}
    showEditor(); status(''); fail(`Conversione non riuscita: ${clean(e)}.`);
  } finally { busy = false; lock?.release().catch(() => {}); }
}

/* ---------- comandi ---------- */
$('file').onchange = e => { openFile(e.target.files[0]); e.target.value = ''; };
addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over'); });
addEventListener('dragleave', () => $('drop').classList.remove('over'));
addEventListener('drop', e => { e.preventDefault(); $('drop').classList.remove('over'); openFile(e.dataTransfer.files[0]); });
$('time').oninput = () => $('tlab').textContent = clock($('time').value - clip.start);
$('time').onchange = refresh;
for (const e of [...document.querySelectorAll('[name=str],[name=col]'), $('swap')]) e.onchange = () => preview && draw(preview.canvas, preview.map, options());
for (const e of document.querySelectorAll('[name=mode]')) e.onchange = () => { modeChosen = true; refresh(); };
$('rot').onclick = () => { rotation = (rotation + 90) % 360; refresh(); };
$('go').onclick = convert;
$('stop').onclick = () => { stopped = true; $('stop').disabled = true; status('Annullo…'); };
$('edit').onclick = () => { showEditor(); refresh(); };
$('other').onclick = () => { loadId++; showEditor(); status(''); fail(''); $('work').hidden = true; $('drop').hidden = false; $('file').focus(); };
addEventListener('beforeunload', e => { if (busy || !saved) e.preventDefault(); });
for (const i of ['save', 'lastlink']) $(i).addEventListener('click', () => { saved = true; });

export { depthFrames, engine, clip }; // per le prove
