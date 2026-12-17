// StillHere scorer (formerly Marginal Paw): the browser half of the models in app/models. No dependencies; runs in browsers and Node.
// Mirrors notebook/19_export_app_model.py (adoption model) and notebook/20_pet_check.py (pet check).
// Checked against Python on real pets by tools/js_check (see docs/RESULTS.md).
// Licence: Apache-2.0 (see LICENSE).

// Python's re (?u)\b\w\w+\b == maximal runs of >= 2 "word" characters. Python's \w = str.isalnum() or "_":
// letters (L*) and numbers (Nd, Nl, No), but not combining marks. JavaScript's \w is ASCII-only, so spell it out.
const WORD_RUN = /[\p{L}\p{N}_]+/gu;
const NAME_GENERIC = /^(?:no name|none|unnamed|kitten|puppy|cat|dog)/;
const cpLen = (s) => { let n = 0; for (const _ of s) n++; return n; };  // Python len() counts code points

export function createScorer({ lgbm, text, heads, meta, petHead, petBin, checks }) {
  const vocab = new Map(Object.entries(text.vocabulary));
  const idf = Float64Array.from(text.idf);
  const comps = text.components.map((r) => Float64Array.from(r));
  const FEATS = lgbm.features;
  const fIndex = new Map(FEATS.map((f, i) => [f, i]));
  const trees = lgbm.trees.map((t) => ({ ...t, cat: t.cat.map((c) => (c === 0 ? null : new Set(c))) }));
  const ridge = { coef: Float64Array.from(heads.pawpularity_ridge.coef), b: heads.pawpularity_ridge.intercept };
  const pca = (p) => ({ mean: Float64Array.from(p.mean), comps: p.components.map((r) => Float64Array.from(r)) });
  const pcaMean = pca(heads.pca_mean_emb), pcaMax = pca(heads.pca_max_emb);

  // ---- description -> 40 SVD numbers (TF-IDF 1-2 grams, sublinear tf, l2 norm) ----
  function textFeatures(desc) {
    const toks = (desc.toLowerCase().match(WORD_RUN) || []).filter((t) => cpLen(t) >= 2);
    const counts = new Map();
    const add = (g) => { const j = vocab.get(g); if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1); };
    for (let i = 0; i < toks.length; i++) { add(toks[i]); if (i + 1 < toks.length) add(toks[i] + " " + toks[i + 1]); }
    let nrm = 0;
    const w = [];
    for (const [j, c] of counts) { const v = (1 + Math.log(c)) * idf[j]; w.push([j, v]); nrm += v * v; }
    nrm = Math.sqrt(nrm) || 1;
    return comps.map((row) => { let s = 0; for (const [j, v] of w) s += row[j] * v; return s / nrm; });
  }

  // ---- photos (each = 768 numbers from the ONNX model) -> Pawpularity + PCA features ----
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const photoScore = (emb) => dot(emb, ridge.coef) + ridge.b;  // predicted Pawpularity (1-100 scale) of one photo
  const project = (v, p) => p.comps.map((row) => { let s = 0; for (let i = 0; i < v.length; i++) s += (v[i] - p.mean[i]) * row[i]; return s; });

  function photoFeatures(embs) {  // embs in listing order: embs[0] is the cover photo (#1)
    const out = {};
    if (!embs.length) {
      for (const f of FEATS) if (/^(pawp_|pm\d|px\d)/.test(f)) out[f] = NaN;
      return out;
    }
    const sc = embs.map(photoScore);
    out.pawp_mean = sc.reduce((a, b) => a + b, 0) / sc.length;
    out.pawp_max = Math.max(...sc);
    out.pawp_first = sc[0];
    const d = embs[0].length;
    const mean = new Float64Array(d), mx = new Float64Array(d).fill(-Infinity);
    for (const e of embs) for (let i = 0; i < d; i++) { mean[i] += e[i] / embs.length; if (e[i] > mx[i]) mx[i] = e[i]; }
    project(mean, pcaMean).forEach((v, j) => (out["pm" + j] = v));
    project(mx, pcaMax).forEach((v, j) => (out["px" + j] = v));
    return out;
  }

  // ---- listing form -> derived numbers (same formulas as notebook/adoption_common.load) ----
  function listingFeatures(p) {
    const desc = p.Description || "", name = p.Name || "";
    const o = {};
    for (const k of ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
      "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]) o[k] = Number(p[k]);
    o.desc_len = cpLen(desc);
    o.desc_words = desc.split(/\s+/).filter(Boolean).length;
    o.desc_has_digit = /\p{Nd}/u.test(desc) ? 1 : 0;
    o.desc_excl = desc.split("!").length - 1;
    o.has_name = name.length > 0 ? 1 : 0;
    o.name_len = cpLen(name);
    o.name_generic = NAME_GENERIC.test(name.toLowerCase()) ? 1 : 0;
    o.is_free = o.Fee === 0 ? 1 : 0;
    o.age_years = o.Age / 12;
    o.mixed_breed = o.Breed2 > 0 || o.Breed1 === 307 ? 1 : 0;
    o.n_colors = [o.Color1, o.Color2, o.Color3].filter((c) => c > 0).length;
    o.photos_per_qty = o.PhotoAmt / Math.max(o.Quantity, 1);
    o.care_score = [o.Vaccinated, o.Dewormed, o.Sterilized].filter((v) => v === 1).length;
    o.sent_local_nsent = desc.split(/[.!?]+/).filter((s) => s.trim().length > 0).length;
    return o;
  }

  function featureRow(pet, embs) {
    const f = { ...listingFeatures(pet), ...photoFeatures(embs) };
    textFeatures(pet.Description || "").forEach((v, k) => (f["svd" + k] = v));
    return FEATS.map((name) => { const v = f[name]; if (v === undefined) throw new Error("missing feature " + name); return v; });
  }

  // ---- LightGBM trees (compact JSON; leaf k stored as -(k+1)) ----
  function treePredict(row) {
    let s = 0;
    for (const t of trees) {
      let n = t.root;
      while (n >= 0) {
        let x = row[t.f[n]], left;
        const cats = t.cat[n];
        if (cats) left = !Number.isNaN(x) && x >= 0 && cats.has(Math.trunc(x));
        else {
          const mt = t.mt[n];
          if (Number.isNaN(x) && mt !== 2) x = 0;
          if ((mt === 1 && x === 0) || (mt === 2 && Number.isNaN(x))) left = t.dl[n] === 1;
          else left = x <= t.t[n];
        }
        n = left ? t.l[n] : t.r[n];
      }
      s += t.leaves[-n - 1];
    }
    return s;
  }

  function scorePet(pet, embs) {
    const row = featureRow(pet, embs);
    const raw = treePredict(row);
    const cls = meta.cutpoints.filter((c) => raw >= c).length;  // == numpy.digitize(raw, sorted cutpoints)
    return { raw, cls, className: meta.classes[cls], needsHelp: raw >= meta.stuck_threshold_top20pct, row };
  }

  // ---- pet check: Meta's ImageNet layer on the same 768 numbers (int8 per row) ----
  let pc = null;
  if (petHead && petBin) {
    const [R, C] = petHead.layout.weight_int8;
    const W = new Int8Array(petBin, 0, R * C);
    const dv = new DataView(petBin, R * C);
    const scale = new Float32Array(R), bias = new Float32Array(R);
    for (let i = 0; i < R; i++) { scale[i] = dv.getFloat32(4 * i, true); bias[i] = dv.getFloat32(4 * (R + i), true); }
    pc = { R, C, W, scale, bias, dog: petHead.dog_classes, cat: petHead.cat_classes };
  }

  function petCheck(emb, greySpread) {
    if (!pc) throw new Error("pet head not loaded");
    const z = new Float64Array(pc.R);
    for (let r = 0; r < pc.R; r++) {
      let s = 0; const off = r * pc.C;
      for (let i = 0; i < pc.C; i++) s += pc.W[off + i] * emb[i];
      z[r] = s * pc.scale[r] + pc.bias[r];
    }
    const bestDog = Math.max(...pc.dog.map((i) => z[i])), bestCat = Math.max(...pc.cat.map((i) => z[i]));
    const best = Math.max(bestDog, bestCat);
    let rank = 0; for (let r = 0; r < pc.R; r++) if (z[r] > best) rank++;
    const blank = greySpread !== undefined && greySpread < petHead.blank_std_below;
    const gap = bestDog - bestCat;
    return {
      looksLikePet: rank < petHead.top_k && !blank, blank, rank,
      kind: Math.abs(gap) >= petHead.sure_gap ? (gap >= 0 ? "dog" : "cat") : "unsure",
    };
  }

  // ---- extra photo checks (notebook/29_photo_checks.py): linear heads on the same 768 numbers ----
  // blur: logistic on [768 numbers, log(1 + edgeFrac), log(1 + lapVar)]; dark: highlights too dim;
  // kind: real pet / drawing-toy-statue of a pet / other animal / no animal; ai: may be AI-made (a hint, never proof).
  const sig = (z) => 1 / (1 + Math.exp(-z));
  // kind check with one hidden layer: h = relu(x . w1 * w1_scale + b1), z = h . w2 + b2 (w1 int8, row-major [768][H])
  let w1 = null;
  function kindMLP(emb) {
    const K = checks.kind.mlp, H = K.hidden;
    if (!w1) { const b = atob(K.w1_int8_b64); w1 = new Int8Array(b.length); for (let i = 0; i < b.length; i++) w1[i] = b.charCodeAt(i) << 24 >> 24; }
    const h = new Float64Array(H);
    for (let i = 0, n = emb.length; i < n; i++) { const v = emb[i]; if (v === 0) continue; const o = i * H; for (let j = 0; j < H; j++) h[j] += v * w1[o + j]; }
    for (let j = 0; j < H; j++) h[j] = Math.max(0, h[j] * K.w1_scale[j] + K.b1[j]);
    return K.b2.map((b, k) => { let z = b; for (let j = 0; j < H; j++) z += h[j] * K.w2[j][k]; return z; });
  }
  function photoChecks(emb, look) {
    if (!checks) return null;
    const out = {};
    if (checks.dark && look) out.dark = look.p95 < checks.dark.p95_below;
    if (checks.blur && look) {
      const c = checks.blur.coef, n = emb.length;
      const z = checks.blur.intercept + dot(emb, c.slice(0, n)) + c[n] * Math.log1p(look.edgeFrac) + c[n + 1] * Math.log1p(look.lapVar);
      out.blurP = sig(z); out.blurry = out.blurP >= checks.blur.threshold;
    }
    // from_model (step 32): the photo model has a second output, 4 logits from its own wrong-photo branch;
    // p = model_weight * softmax(those) + (1 - model_weight) * softmax(MLP on the 768 numbers)
    const K = checks.kind, soft = (z) => { const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
    let p = null;
    if (K && K.from_model) {
      if (emb.kindLogits) {
        const wm = K.model_weight ?? 1, pm = soft(emb.kindLogits), pl = K.mlp && wm < 1 ? soft(kindMLP(emb)) : null;
        p = pl ? pm.map((v, k) => wm * v + (1 - wm) * pl[k]) : pm;
      }
    } else if (K) p = soft(K.mlp ? kindMLP(emb) : K.W.map((w, k) => dot(emb, w) + K.b[k]));
    if (p) {
      const k = p.indexOf(Math.max(...p));
      out.kindP = Object.fromEntries(K.classes.map((c, j) => [c, p[j]]));
      out.kind = K.classes[k]; out.kindSure = p[k] >= (K.min_p ?? 0.5);
    }
    if (checks.ai) { out.aiP = sig(dot(emb, checks.ai.coef) + checks.ai.intercept); out.maybeAI = out.aiP >= checks.ai.threshold; }
    return out;
  }

  return { FEATS, textFeatures, photoFeatures, photoScore, listingFeatures, featureRow, treePredict, scorePet, petCheck, photoChecks };
}
