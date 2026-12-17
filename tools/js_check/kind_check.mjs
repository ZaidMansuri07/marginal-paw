// Checks the kind (drawing / other animal / no animal) head of app/js/scorer.js against Python reference answers
// (data/js_check/kind_vectors.json, written by notebook/32c from the exported photo_checks.json; stays in data/, never shipped).
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createScorer } from "../../app/js/scorer.js";
const MAIN = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const J = (f) => JSON.parse(readFileSync(path.join(MAIN, "app", "models", f), "utf8"));
const bin = readFileSync(path.join(MAIN, "app", "models", "pet_head.bin"));
const sc = createScorer({ lgbm: J("adoption_lgbm.json"), text: J("text_svd.json"), heads: J("photo_heads.json"), meta: J("adoption_meta.json"),
  petHead: J("pet_head.json"), petBin: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength), checks: J("photo_checks.json") });
const V = JSON.parse(readFileSync(path.join(MAIN, "data", "js_check", "kind_vectors.json"), "utf8"));
let worst = 0, changes = 0; const t0 = performance.now();
V.emb.forEach((e, i) => {
  const emb = Float64Array.from(e); if (V.logits) emb.kindLogits = V.logits[i];  // models with their own wrong-photo output (step 32)
  const o = sc.photoChecks(emb, null), p = Object.values(o.kindP), r = V.p[i];
  p.forEach((v, k) => (worst = Math.max(worst, Math.abs(v - r[k]))));
  const warnJS = o.kind !== "real_pet" && o.kindSure, ri = r.indexOf(Math.max(...r)), warnPy = ri !== 0 && r[ri] >= V.min_p;
  if (warnJS !== warnPy) changes++;
});
console.log(`kind check: ${V.emb.length} photos, worst probability difference ${worst.toExponential(1)}, warning differences ${changes}, ${((performance.now() - t0) / V.emb.length).toFixed(2)} ms per photo`);
if (worst > 1e-6 || changes) process.exit(1);
