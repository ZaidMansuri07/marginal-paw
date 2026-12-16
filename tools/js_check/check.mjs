// Checks app/js/scorer.js against Python reference answers (notebook/22_js_test_vectors.py).
// Run: node tools/js_check/check.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const MAIN = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const { createScorer } = await import(pathToFileURL(path.join(MAIN, "app", "js", "scorer.js")).href);
const j = (f) => JSON.parse(readFileSync(path.join(MAIN, "app", "models", f), "utf8"));
const bin = readFileSync(path.join(MAIN, "app", "models", "pet_head.bin"));
const S = createScorer({
  lgbm: j("adoption_lgbm.json"), text: j("text_svd.json"), heads: j("photo_heads.json"), meta: j("adoption_meta.json"),
  petHead: j("pet_head.json"), petBin: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength),
});
const V = JSON.parse(readFileSync(path.join(MAIN, "data", "js_check", "vectors.json"), "utf8"));
if (V.features.join() !== S.FEATS.join()) throw new Error("feature order differs");

let worstFeat = { d: 0 }, worstRaw = 0, clsChanges = 0, nanMismatch = 0;
const perCase = {};
const t0 = performance.now();
for (const c of V.cases) {
  const pet = { ...c.pet, Name: c.pet.Name ?? "", Description: c.pet.Description ?? "" };
  const r = S.scorePet(pet, c.photos);
  let caseWorst = 0;
  r.row.forEach((v, i) => {
    const ref = c.features[i] === null ? NaN : c.features[i];
    if (Number.isNaN(ref) !== Number.isNaN(v)) { nanMismatch++; console.log("NaN mismatch", c.case, V.features[i], v, ref); return; }
    if (Number.isNaN(ref)) return;
    const d = Math.abs(v - ref);
    caseWorst = Math.max(caseWorst, d);
    if (d > worstFeat.d) worstFeat = { d, feat: V.features[i], case: c.case, js: v, py: ref };
  });
  const dr = Math.abs(r.raw - c.raw);
  worstRaw = Math.max(worstRaw, dr);
  if (r.cls !== c.cls) clsChanges++;
  if (c.case !== "real pet") perCase[c.case] = { featureDiff: caseWorst.toExponential(1), rawDiff: dr.toExponential(1), cls: r.cls, needsHelp: r.needsHelp };
}
const ms = (performance.now() - t0) / V.cases.length;
console.log(`adoption model: ${V.cases.length} pets | worst feature diff ${worstFeat.d.toExponential(2)} (${worstFeat.feat}, ${worstFeat.case}) | ` +
  `worst prediction diff ${worstRaw.toExponential(2)} | class changes ${clsChanges} | NaN mismatches ${nanMismatch} | ${ms.toFixed(1)} ms per pet`);
console.table(perCase);

let pcBad = 0, kindBad = 0, rankBad = 0;
const t1 = performance.now();
for (const p of V.pet_check) {
  const r = S.petCheck(p.emb);
  if (r.looksLikePet !== p.looksLikePet) pcBad++;
  if (r.kind !== p.kind) { kindBad++; console.log("kind differs", r.kind, p.kind, p.gap); }
  if (r.rank !== p.rank) rankBad++;
}
console.log(`pet check: ${V.pet_check.length} photos | pass/flag differs ${pcBad} | dog/cat/unsure differs ${kindBad} | rank differs ${rankBad} | ` +
  `${((performance.now() - t1) / V.pet_check.length).toFixed(2)} ms per photo`);
const ok = worstRaw < 1e-6 && clsChanges === 0 && nanMismatch === 0 && pcBad === 0 && kindBad === 0;
console.log(ok ? "JS PORT VERIFIED" : "JS PORT MISMATCH - fix before shipping");
process.exit(ok ? 0 : 1);
