// Photo side: lazy-load ONNX Runtime + the DINOv2-small int8 model (cached after the first visit), and turn a photo
// into the 768 numbers the scorer uses. Preprocessing matches Python (notebook/15, 17): shortest side 256 (bilinear),
// centre-crop 224, RGB/255, ImageNet mean/std, NCHW float32. Apache-2.0.
const MODEL_URL = new URL("../models/dinov2_s_image_int8_mixed.onnx", import.meta.url).href;
const ORT_DIR = new URL("../vendor/ort/", import.meta.url).href;
const CACHE = "marginal-paw-models-v1";
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let sessionPromise = null, ortMod = null;

async function fetchWithProgress(url, onProgress) {
  let res = null, cache = null;
  try { cache = await caches.open(CACHE); res = await cache.match(url); } catch { /* no Cache API: just download */ }
  const fromCache = !!res;
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`download failed (${res.status})`);
    if (cache) { try { await cache.put(url, res.clone()); } catch { /* storage full: fine */ } }
  }
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || fromCache) { const b = await res.arrayBuffer(); onProgress?.(1, b.byteLength, fromCache); return b; }
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.byteLength;
    onProgress?.(total ? got / total : 0, got, false);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.byteLength; }
  return out.buffer;
}

export function loadPhotoModel(onProgress) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      ortMod = await import(ORT_DIR + "ort.wasm.min.mjs");
      ortMod.env.wasm.wasmPaths = ORT_DIR;
      ortMod.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;
      const buf = await fetchWithProgress(MODEL_URL, onProgress);
      // disable_quant_qdq: unpack the int8 weights once at load instead of on every photo (~25% faster)
      return ortMod.InferenceSession.create(buf, {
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
