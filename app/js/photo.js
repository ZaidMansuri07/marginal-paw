// Photo side: lazy-load ONNX Runtime + the DINOv2-small int8 model (cached after the first visit), and turn a photo
// into the 768 numbers the scorer uses. Preprocessing matches Python (notebook/15, 17): shortest side 256 (bilinear),
// centre-crop 224, RGB/255, ImageNet mean/std, NCHW float32. Apache-2.0.
//
// The two big files (model 22.6 MB, engine 14.5 MB) come from the free jsDelivr CDN first, then from this site.
// If the CDN is slow, this site is tried at the same time (see getAsset). Every copy, from any source
// or the local cache, must match its SHA-256 below before it is used.
// Why: on 16 Dec 2026 this site's free host sent the model at ~40 KB/s to one tester (10+ min), while
// jsDelivr ran at ~3.7 MB/s on the same connection.
const ORT_DIR = new URL("../vendor/ort/", import.meta.url).href;
const CDN_MODEL = "https://cdn.jsdelivr.net/gh/ZaidMansuri07/marginal-paw@model-v1/cdn/dinov2_s_image_int8_mixed.onnx";
const ASSETS = {
  model: { bytes: 22557408, sha256: "352ebc25bda905714e267f49bc070f5b1dbae37f26827c3b014ea77aa6fe4e1d",
    local: new URL("../models/dinov2_s_image_int8_mixed.onnx", import.meta.url).href,
    cdn: [CDN_MODEL + ".part0", CDN_MODEL + ".part1"] },
  wasm: { bytes: 14848852, sha256: "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d",
    local: ORT_DIR + "ort-wasm-simd-threaded.wasm",
    cdn: ["https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm"] },
};
const CACHE = "marginal-paw-models-v1";
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const STALL_MS = 30000;  // no new bytes for this long = give up on that source (slow is fine, stuck is not)
let sessionPromise = null, ortMod = null;

// One download with live byte counts. Aborts if the connection stalls or if `signal` fires (another source won).
async function downloadOnce(url, signal, onBytes) {
  const ctl = new AbortController();
  const stop = () => ctl.abort();
  if (signal) { if (signal.aborted) stop(); else signal.addEventListener("abort", stop, { once: true }); }
  let stalled = false;
  const arm = () => setTimeout(() => { stalled = true; ctl.abort(); }, STALL_MS);
  let timer = arm();
  try {
    const res = await fetch(url, { signal: ctl.signal });
    if (!res.ok) throw new Error(`download failed (${res.status})`);
    if (!res.body) { const b = await res.arrayBuffer(); onBytes(b.byteLength); return new Uint8Array(b); }
    const reader = res.body.getReader(), parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      clearTimeout(timer); timer = arm();
      parts.push(value); got += value.byteLength; onBytes(got);
    }
    return joinBytes(parts, got);
  } catch (e) {
    throw stalled ? new Error("the download stalled") : ctl.signal.aborted ? new Error("cancelled") : e;
  } finally { clearTimeout(timer); if (signal) signal.removeEventListener("abort", stop); }
}
const joinBytes = (parts, n) => { const out = new Uint8Array(n); let o = 0; for (const p of parts) { out.set(p, o); o += p.byteLength; } return out; };
const sha256 = async (buf) => [...new Uint8Array(await crypto.subtle.digest("SHA-256", buf))].map((b) => b.toString(16).padStart(2, "0")).join("");

// All parts of one source, in parallel. If one part fails, the others are stopped too.
async function downloadSource(urls, signal, onBytes) {
  const inner = new AbortController();
  const stop = () => inner.abort();
  if (signal.aborted) stop(); else signal.addEventListener("abort", stop, { once: true });
  const got = urls.map(() => 0);
  try {
    const parts = await Promise.all(urls.map((u, i) => downloadOnce(u, inner.signal, (n) => { got[i] = n; onBytes(got.reduce((s, x) => s + x, 0)); })));
    return joinBytes(parts, parts.reduce((s, p) => s + p.byteLength, 0)).buffer;
  } catch (e) { inner.abort(); throw e; } finally { signal.removeEventListener("abort", stop); }
}

// One asset: local cache, else the CDN. If the CDN looks slow after a few seconds (would need > HEDGE_SECS more),
// this site starts too, in parallel; the first copy that passes the hash check wins and the other is stopped.
// Same if a source fails outright. Returns an ArrayBuffer that passed the hash check.
const HEDGE_FIRST_MS = 4000, HEDGE_EVERY_MS = 2000, HEDGE_SECS = 20;
async function getAsset(a, onBytes, stop) {
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(a.local);
    if (hit) { const b = await hit.arrayBuffer(); if (await sha256(b) === a.sha256) { onBytes(a.bytes, true); return b; } }
  } catch { /* no Cache API: just download */ }
  const sources = [a.cdn, [a.local]];
  const got = sources.map(() => 0), ctls = [], errors = [];
  const report = () => onBytes(Math.max(...got), false);
  return new Promise((resolve, reject) => {
    let done = false, hedge = null;
    const t0 = performance.now();
    // the other big file failed: stop this one too (no point using the connection for half a model)
    const quit = () => { if (done) return; done = true; clearTimeout(hedge); ctls.forEach((c) => c && c.abort()); reject(new Error("cancelled")); };
    if (stop) { if (stop.aborted) { quit(); return; } stop.addEventListener("abort", quit, { once: true }); }
    const start = (k) => {
      if (done || k >= sources.length || ctls[k]) return;
      const ctl = new AbortController(); ctls[k] = ctl;
      downloadSource(sources[k], ctl.signal, (n) => { got[k] = n; report(); })
        .then(async (buf) => {
          if (done) return;
          if (await sha256(buf) !== a.sha256) throw new Error("file check failed");
          if (done) return;
          done = true; clearTimeout(hedge);
          ctls.forEach((c, j) => { if (j !== k && c) c.abort(); });
          if (cache) { try { await cache.put(a.local, new Response(buf.slice(0), { headers: { "content-type": "application/octet-stream" } })); } catch { /* storage full: fine */ } }
          resolve(buf);
        })
        .catch((e) => {
          if (done) return;
          console.warn("photo model source failed:", sources[k][0], e.message);
          errors.push(e); got[k] = 0; report();
          if (k + 1 < sources.length && !ctls[k + 1]) start(k + 1);
          else if (errors.length === ctls.filter(Boolean).length) { done = true; clearTimeout(hedge); reject(errors[0]); }
        });
    };
    const check = () => {
      if (done || ctls[1]) return;
      const secs = (performance.now() - t0) / 1000, rate = got[0] / secs;
      if (rate <= 0 || (a.bytes - got[0]) / rate > HEDGE_SECS) { console.info("photo model: CDN slow, also trying this site"); start(1); }
      else hedge = setTimeout(check, HEDGE_EVERY_MS);
    };
    start(0);
    hedge = setTimeout(check, HEDGE_FIRST_MS);
  });
}

// Threads: phones get 2. Most phone chips have only 2 fast cores, and with more threads every step waits for the
// slow cores. Measured 16 Dec 2026 on our Android test phone (8 cores): 1 thread 1.07 s per photo, 2 threads 0.56 s,
// 3 threads 2.1 s, 4 threads 1.15 s, 8 threads 1.24 s. Computers: up to 4 (laptop, 4 threads: 0.12 s per photo).
function pickThreads() {
  if (!self.crossOriginIsolated) return 1;  // threads need the COOP/COEP headers
  const cores = navigator.hardwareConcurrency || 4;
  const phone = navigator.userAgentData?.mobile ?? /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  return Math.max(1, Math.min(phone ? 2 : 4, cores));
}

// onProgress(fraction 0-1, MB so far, total MB, fromCache)
export function loadPhotoModel(onProgress) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const engine = import(ORT_DIR + "ort.wasm.min.mjs");  // small; loads while the big files download
      const total = ASSETS.model.bytes + ASSETS.wasm.bytes, done = { model: 0, wasm: 0 }, cached = { model: false, wasm: false };
      const stop = new AbortController();
      const tick = (k) => (n, c) => { if (stop.signal.aborted) return; done[k] = n; cached[k] = c;
        const sum = done.model + done.wasm; onProgress?.(Math.min(1, sum / total), sum / 1e6, total / 1e6, cached.model && cached.wasm); };
      onProgress?.(0, 0, total / 1e6, false);
      const [model, wasm, mod] = await Promise.all([getAsset(ASSETS.model, tick("model"), stop.signal),
        getAsset(ASSETS.wasm, tick("wasm"), stop.signal), engine]).catch((e) => { stop.abort(); throw e; });
      ortMod = mod;
      ortMod.env.wasm.wasmPaths = ORT_DIR;
      ortMod.env.wasm.numThreads = pickThreads();
      ortMod.env.wasm.wasmBinary = wasm;  // the engine uses these checked bytes instead of fetching its own copy
      // disable_quant_qdq: unpack the int8 weights once at load instead of on every photo (~25% faster)
      return ortMod.InferenceSession.create(model, {
        executionProviders: ["wasm"], graphOptimizationLevel: "all", extra: { session: { disable_quant_qdq: "1" } },
      });
    })().catch((e) => { sessionPromise = null; throw e; });
  }
  return sessionPromise;
}

export const photoThreads = () => (ortMod ? ortMod.env.wasm.numThreads : null);

// Decode once; return model input, grey spread (blank check, same as Python: std of a 64x64 grey thumbnail),
// a small JPEG thumbnail for the page, and the decoded bitmap for cards.
export async function preparePhoto(file) {
  const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
  const s = 256 / Math.min(bmp.width, bmp.height);
  const cw = 224 / s, sx = (bmp.width - cw) / 2, sy = (bmp.height - cw) / 2;
  const c = new OffscreenCanvas(224, 224), g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.drawImage(bmp, sx, sy, cw, cw, 0, 0, 224, 224);
  const d = g.getImageData(0, 0, 224, 224).data, n = 224 * 224, x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) x[ch * n + i] = (d[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];

  const t = new OffscreenCanvas(64, 64), tg = t.getContext("2d", { willReadFrequently: true });
  tg.imageSmoothingEnabled = true; tg.imageSmoothingQuality = "high";
  tg.drawImage(bmp, 0, 0, 64, 64);
  const td = tg.getImageData(0, 0, 64, 64).data;
  let sum = 0, sum2 = 0;
  for (let i = 0; i < 64 * 64; i++) {
    const v = (td[i * 4] * 299 + td[i * 4 + 1] * 587 + td[i * 4 + 2] * 114) / 1000;
    sum += v; sum2 += v * v;
  }
  const mean = sum / 4096, greySpread = Math.sqrt(Math.max(0, sum2 / 4096 - mean * mean));

  const tw = 360, th = Math.round(tw * bmp.height / bmp.width);
  const tc = new OffscreenCanvas(tw, th); tc.getContext("2d").drawImage(bmp, 0, 0, tw, th);
  const thumbBlob = await tc.convertToBlob({ type: "image/jpeg", quality: 0.82 });
  const thumb = await new Promise((r) => { const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(thumbBlob); });
  return { x, greySpread, thumb, bitmap: bmp };
}

export async function embedPhoto(x) {
  const sess = await loadPhotoModel();
  const out = await sess.run({ pixels: new ortMod.Tensor("float32", x, [1, 3, 224, 224]) });
  return Float64Array.from(out.embedding.data);
}
