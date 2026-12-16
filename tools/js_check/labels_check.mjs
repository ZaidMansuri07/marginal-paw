// Proves the short dropdown lists in app/models/labels.json lose nothing:
// a breed or state the model never splits on predicts EXACTLY like "Other" (9999 / 99999).
// Run: node tools/js_check/labels_check.mjs   (needs data/js_check/vectors.json from notebook/22)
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
const L = j("labels.json");
const V = JSON.parse(readFileSync(path.join(MAIN, "data", "js_check", "vectors.json"), "utf8"));
const breedIds = new Set(L.breeds.map((b) => b.id)), stateIds = new Set(L.states.map((s) => s.id));
const toApp = (p) => ({
  ...p,
  Breed1: breedIds.has(p.Breed1) ? p.Breed1 : L.other_breed,
  Breed2: p.Breed2 === 0 || breedIds.has(p.Breed2) ? p.Breed2 : L.other_breed,
  State: stateIds.has(p.State) ? p.State : L.other_state,
});
const prep = (c) => ({ ...c.pet, Name: c.pet.Name ?? "", Description: c.pet.Description ?? "" });

// 1) every test pet, mapped to what the app's dropdowns can express
let changed = 0, worst = 0;
for (const c of V.cases) {
  const pet = prep(c), mapped = toApp(pet);
  if (mapped.Breed1 !== pet.Breed1 || mapped.Breed2 !== pet.Breed2 || mapped.State !== pet.State) changed++;
  worst = Math.max(worst, Math.abs(S.scorePet(pet, c.photos).raw - S.scorePet(mapped, c.photos).raw));
}
console.log(`test pets: ${V.cases.length} | had a breed/state not in the list: ${changed} | worst prediction change ${worst}`);

// 2) brute force: every breed ID 1..307 not in the list, and every unlisted state, on 20 pets
let w2 = 0, tried = 0;
const unusedBreeds = [...Array(308).keys()].slice(1).filter((i) => !breedIds.has(i));
const unusedStates = [41367, 41415, 41380, 41342];  // Kelantan, Labuan, Perlis, Sarawak
for (const c of V.cases.slice(0, 20)) {
  const pet = prep(c);
  const b1 = S.scorePet({ ...pet, Breed1: L.other_breed }, c.photos).raw;
  const b2 = S.scorePet({ ...pet, Breed2: L.other_breed }, c.photos).raw;
  const st = S.scorePet({ ...pet, State: L.other_state }, c.photos).raw;
  for (const id of unusedBreeds) {
    w2 = Math.max(w2, Math.abs(S.scorePet({ ...pet, Breed1: id }, c.photos).raw - b1), Math.abs(S.scorePet({ ...pet, Breed2: id }, c.photos).raw - b2));
    tried += 2;
  }
  for (const id of unusedStates) { w2 = Math.max(w2, Math.abs(S.scorePet({ ...pet, State: id }, c.photos).raw - st)); tried++; }
}
console.log(`brute force: ${tried} swaps (${unusedBreeds.length} unlisted breed IDs, ${unusedStates.length} unlisted states) | worst change ${w2}`);
const ok = worst === 0 && w2 === 0;
console.log(ok ? "LABELS VERIFIED: the short lists give identical predictions" : "LABELS MISMATCH");
process.exit(ok ? 0 : 1);
