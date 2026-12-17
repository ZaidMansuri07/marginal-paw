// StillHere (formerly Marginal Paw) - page logic. Models: scorer.js (listing + pet check), photo.js (photo model). Apache-2.0.
import { createScorer } from "./scorer.js";
import { loadPhotoModel, preparePhoto, embedPhoto, photoThreads } from "./photo.js";
import * as store from "./store.js";
import { forecast, monthlyHistory } from "./forecast.js";
import { thankYouPost, sponsorCard, groupCard, updateCard, canvasToBlob, canvasToBlobURL } from "./cards.js";
import { facts, ageText, sponsorCaption, groupCaption, thankCaption, updateCaption } from "./captions.js";
import { daysIn, milestone, cleanRef, makeRef, normPet, progress, board, nextPet, waitedOf, daysSincePost, news, markPosted, isoDay } from "./campaign.js";
import { parseCSV, rowsToPets, matchPhotos, templateCSV } from "./bulk.js";
import { zipBlob } from "./zip.js";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtRM = (v) => "RM " + (Math.round(v * 100) / 100).toLocaleString("en-MY", { maximumFractionDigits: 2 });
const careDaysText = (rm, cost) => { const d = Math.floor(10 * rm / cost) / 10; return `${d} day${d === 1 ? "" : "s"}`; };  // round DOWN: never overclaim
const todayISO = () => new Date(Date.now() - new Date().getTimezoneOffset() * 6e4).toISOString().slice(0, 10);
const fileSafe = (s) => String(s).replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "").slice(0, 40) || "pet";
const MODELS = new URL("../models/", import.meta.url).href;
const getJSON = (f) => fetch(MODELS + f).then((r) => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.json(); });

let S = store.load();
const costPD = () => Number(S.shelter.costPerDay) || 0;
function normAll() { const refs = []; for (const p of S.pets) { normPet(p, costPD(), refs); refs.push(p.ref); } }  // older saves: add the new fields
normAll();
const validDay = (s) => (/^\d{4}-\d{2}-\d{2}$/.test(s || "") && s <= todayISO() ? s : null);
const defaultItems = () => (costPD() > 0 ? [{ id: store.uid(), what: "Food and care, 30 days", rm: Math.round(30 * costPD()) }] : []);
const firstLine = (desc) => { const s = String(desc || "").trim().split(/(?<=[.!?])\s+/)[0] || ""; return s.length >= 12 && s.length <= 140 ? s : ""; };
const real = () => S.mode === "real";
const persist = () => { if (!store.save(S)) toast("This browser's storage is full: download a backup, then delete old campaigns."); };
function toast(msg, ms = 3500) {
  const t = document.createElement("div"); t.className = "toast"; t.textContent = msg; document.body.append(t);
  setTimeout(() => t.remove(), ms);
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied. Paste it into Instagram, Facebook or WhatsApp."); }
  catch { prompt("Copy this text:", text); }
}

// ---- models (small JSON files load at start; the 8.9 MB photo model only when the first photo is added) ----
const labelsP = getJSON("labels.json");
const calP = getJSON("calibration.json");
const checksP = getJSON("photo_checks.json").catch(() => null);  // optional: blur / dark / drawing / other animal / AI-made
const scorerP = Promise.all(["adoption_lgbm.json", "text_svd.json", "photo_heads.json", "adoption_meta.json", "pet_head.json"].map(getJSON)
  .concat(fetch(MODELS + "pet_head.bin").then((r) => r.arrayBuffer()), checksP))
  .then(([lgbm, text, heads, meta, petHead, petBin, checks]) => createScorer({ lgbm, text, heads, meta, petHead, petBin, checks }));
scorerP.catch((e) => toast("Could not load the listing model: " + e.message, 8000));
const pilotP = fetch(new URL("../pilot.json", import.meta.url)).then((r) => (r.ok ? r.json() : {})).catch(() => ({}));

// ---- saved pictures (IndexedDB). Old versions kept the cover inside localStorage: move it. ----
const coverOf = (p) => (p.coverId && store.images.get(p.coverId)) || p.cover || null;
const imagesP = store.loadImages()
  .catch((e) => { console.warn(e); toast("This browser does not keep pictures (private window?). Photos and your QR will be lost when you close it.", 8000); })
  .then(async () => {
    let moved = false;
    for (const p of S.pets) if (p.cover && !p.coverId) {
      try { await store.putImage("cover:" + p.id, p.cover); p.coverId = "cover:" + p.id; delete p.cover; moved = true; } catch { /* keep inline */ }
    }
    if (moved) persist();
  });

// ---- mode banner ----
function renderBanner() {
  $("#banner").innerHTML = real()
    ? 'Real pilot: the amounts here are the gifts <b>you</b> record. Everything stays in this browser, so download a backup every week (Shelter tab).'
    : 'Demo: payments are <b>simulated</b>, no money moves. Everything you enter stays in this browser. <a href="#" id="go-real">Using it for real?</a>';
  $("#banner").classList.toggle("real", real());
  const go = $("#go-real"); if (go) go.onclick = (e) => { e.preventDefault(); showTab("dash"); $("#s-mode").focus(); };
  $("#camp-lead").textContent = real()
    ? "Longest wait first. Donors pay you directly, with each pet's reference; record each gift when it reaches your bank."
    : "Longest wait first. In this demo, gifts are simulated: try one and watch the list fill up.";
  $("#rec-row").classList.toggle("hidden", !real());
}

// ---- tabs ----
function showTab(name) {
  $$("nav button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("on", t.id === "tab-" + name));
  if (name === "campaigns") renderCampaigns();
  if (name === "dash") renderDash();
  scrollTo(0, 0);
}
$$("nav button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

// ---- listing form ----
let LABELS = null, typeTouched = false;
const breedName = (id) => LABELS?.breeds.find((b) => b.id === id)?.name || "";
function fillBreeds() {
  const t = Number($("#f-type").value);
  const common = t === 1 ? [307] : [266, 265, 264, 307];
  const byId = new Map(LABELS.breeds.map((b) => [b.id, b]));
  const rest = LABELS.breeds.filter((b) => b.type === t && !common.includes(b.id));
  const opts = [...common.map((id) => byId.get(id)), ...rest, byId.get(LABELS.other_breed)].filter(Boolean)
    .map((b) => `<option value="${b.id}">${esc(b.name)}</option>`).join("");
  $("#f-breed1").innerHTML = opts;
  $("#f-breed2").innerHTML = '<option value="0">None</option>' + opts;
}
labelsP.then((L) => {
  LABELS = L;
  fillBreeds();
  const co = L.colors.map((c) => `<option value="${c.id}">${esc(c.name)}</option>`).join("");
  $$("select.colors").forEach((s) => (s.innerHTML = (s.classList.contains("opt") ? '<option value="0">None</option>' : "") + co));
  $("#f-state").innerHTML = L.states.map((s) => `<option value="${s.id}"${s.name === "Selangor" ? " selected" : ""}>${esc(s.name)}</option>`).join("");
}).catch((e) => toast("Could not load the form lists: " + e.message, 8000));
$("#f-type").addEventListener("change", () => { typeTouched = true; fillBreeds(); });

function readForm() {
  const f = Object.fromEntries(new FormData($("#pet-form")).entries());
  const num = (k, lo, hi, d = 0) => { const v = Number(f[k]); return Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d; };
  return {
    Type: num("Type", 1, 2, 1), Name: (f.Name || "").trim(), Age: Math.round(num("AgeNum", 0, 300) * Number(f.AgeUnit || 1)),
    Gender: num("Gender", 1, 3, 1), Breed1: num("Breed1", 0, 9999), Breed2: num("Breed2", 0, 9999),
    Color1: num("Color1", 0, 9), Color2: num("Color2", 0, 9), Color3: num("Color3", 0, 9),
    MaturitySize: num("MaturitySize", 0, 4, 2), FurLength: num("FurLength", 0, 3, 1), Vaccinated: num("Vaccinated", 1, 3, 2),
    Dewormed: num("Dewormed", 1, 3, 2), Sterilized: num("Sterilized", 1, 3, 2), Health: num("Health", 1, 3, 1),
    Quantity: Math.round(num("Quantity", 1, 20, 1)), Fee: num("Fee", 0, 3000), State: num("State", 0, 99999),
    VideoAmt: Math.round(num("VideoAmt", 0, 10)), Description: f.Description || "",
  };
}
const infoOf = (pet) => ({ Type: pet.Type, Age: pet.Age, Gender: pet.Gender, breed: breedName(pet.Breed1), Quantity: pet.Quantity,
  Vaccinated: pet.Vaccinated, Dewormed: pet.Dewormed, Sterilized: pet.Sterilized });

// ---- photos ----
const photos = [];  // { id, status, keep, thumb, bitmap, grey, emb, score, check, err, job }
let queue = Promise.resolve(), lastStatus = "", modelReady = false, modelLoading = false, openModelGate;
const modelGate = new Promise((r) => (openModelGate = r));  // photos wait here; a failed download never re-runs per photo
function setModelStatus(html) { if (html !== lastStatus) { $("#model-status").innerHTML = html; lastStatus = html; } }
function ensureModel() {
  if (modelReady || modelLoading) return;
  modelLoading = true;
  loadPhotoModel((frac, mb, totalMb, cached) => setModelStatus(cached ? "Loading the photo model saved on this device..."
    : `Downloading the photo model once (${mb.toFixed(0)} of ${totalMb.toFixed(0)} MB). Next time it opens instantly.<div class="progress"><i style="width:${Math.round(frac * 100)}%"></i></div>`))
    .then(() => { modelReady = true; modelLoading = false; openModelGate(); renderPhotos();
      setModelStatus(`Photo model ready. It runs on this device (${photoThreads()} thread${photoThreads() > 1 ? "s" : ""}); your photos are not uploaded.`); })
    .catch((e) => {
      modelLoading = false;
      setModelStatus(`<span class="warn">Could not load the photo model (${esc(e.message)}). The internet may be slow right now. Your photos will wait here; press Try again. You can still check the listing without photos.</span> <button class="btn small" id="retry-model" type="button">Try again</button>`);
      $("#retry-model").onclick = ensureModel;
    });
}
async function processPhoto(p, file) {
  try {
    const prep = await preparePhoto(file);
    Object.assign(p, { thumb: prep.thumb, bitmap: prep.bitmap, grey: prep.greySpread, look: prep.look, status: "checking" });
    renderPhotos();
    await modelGate;
    const emb = await embedPhoto(prep.x), sc = await scorerP;
    p.emb = emb; p.score = sc.photoScore(emb); p.check = sc.petCheck(emb, p.grey); p.checks = sc.photoChecks(emb, p.look);
    p.problem = photoProblem(p);
    if (!p.problem) p.status = "done"; else { p.status = "ask"; p.keep = false; }
    maybePrefillType();
  } catch (e) {
    p.status = "error"; p.keep = false;
    p.err = p.thumb ? "The photo model could not read this photo." : "Could not open this file as a photo (iPhone HEIC? Save it as JPEG).";
    console.warn(e);
  }
  renderPhotos();
}
function addFiles(files) {
  const list = [...files].filter((f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif)$/i.test(f.name));
  if (!list.length) { toast("Please choose photo files."); return; }
  const room = 12 - photos.length;
  if (room <= 0) { toast("Up to 12 photos per pet."); return; }
  if (list.length > room) toast(`Added the first ${room} (max 12 photos).`);
  ensureModel();
  for (const f of list.slice(0, room)) {
    const p = { id: store.uid(), status: "reading", keep: true };
    photos.push(p);
    if (f.size > 25e6) { Object.assign(p, { status: "error", keep: false, err: "Larger than 25 MB." }); continue; }
    p.job = queue = queue.then(() => processPhoto(p, f));  // one photo at a time: phones have little memory
  }
  renderPhotos();
}
$("#photo-input").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));

function maybePrefillType() {
  if (typeTouched) return;
  const p = photos.find((x) => x.keep && x.check && x.check.kind !== "unsure");
  if (!p) return;
  const v = p.check.kind === "dog" ? "1" : "2";
  if ($("#f-type").value !== v) { $("#f-type").value = v; if (LABELS) fillBreeds(); }
  $("#form-note").textContent = `"${p.check.kind === "dog" ? "Dog" : "Cat"}" was guessed from the photo. Change it if wrong.`;
}
// Why a photo needs a second look (it is never blocked: "Keep anyway" is always offered). null = fine.
function photoProblem(p) {
  if (p.check.blank) return "This photo looks blank or too dark.";
  const k = p.checks;
  if (k && k.kindSure && k.kind === "fake_pet") return "This looks like a drawing, cartoon, toy, statue or computer-made picture, not a real photo of a pet.";
  if (k && k.kindSure && k.kind === "other_animal") return "This looks like another animal, not a cat or dog.";
  if (!p.check.looksLikePet || (k && k.kindSure && k.kind === "no_animal")) return "We could not see a cat or dog.";
  return null;
}
// Softer hints shown under a photo that passed (never block it).
function photoHints(p) {
  const k = p.checks, out = [];
  if (!k) return out;
  if (k.dark) out.push("Looks dark: try daylight or a brighter room.");
  if (k.blurry && !k.dark) out.push("Looks blurry: hold the phone still and tap the pet's face to focus.");  // dark photos lose edges too
  if (k.maybeAI) out.push("May be AI-made. Please use real photos of this pet.");
  return out;
}
const keptPhotos = () => photos.filter((p) => p.keep && p.emb);
function renderPhotos() {
  const kept = keptPhotos();
  const order = [...kept].sort((a, b) => b.score - a.score);
  const rank = new Map(order.map((p, i) => [p.id, i + 1]));
  const lo = order.length ? order[order.length - 1].score : 0, hi = order.length ? order[0].score : 1;
  const cover = kept[0], best = order[0];
  $("#photo-grid").innerHTML = photos.map((p) => {
    const img = p.thumb ? `<img src="${p.thumb}" alt="">` : '<div style="aspect-ratio:1;background:var(--soft)"></div>';
    let info = "";
    if (p.status === "reading" || p.status === "checking") info = `<span class="muted">${!modelReady ? "Waiting for the photo model (see above)..." : p.status === "reading" ? "Opening..." : "Checking..."}</span>`;
    else if (p.status === "error") info = `<span class="warn">⚠ ${esc(p.err)}</span><br><button class="btn small" data-act="remove" type="button">Remove</button>`;
    else if (p.status === "ask" && !p.keep) info = `<span class="warn">⚠ ${esc(p.problem || "We could not see a cat or dog.")}</span>
      <div class="row"><button class="btn small" data-act="keep" type="button">Keep anyway</button><button class="btn small" data-act="remove" type="button">Remove</button></div>`;
    else {
      const w = hi > lo ? 15 + 85 * (p.score - lo) / (hi - lo) : 100;
      const kind = p.check.kind === "unsure" ? "a pet" : `a ${p.check.kind}`;
      const ok = !p.problem;
      info = `<span class="${ok ? "ok" : "warn"}">${ok ? "✓ Looks like " + kind : "Kept by you"}</span>
        ${photoHints(p).map((h) => `<br><span class="small warn">⚠ ${esc(h)}</span>`).join("")}
        <div class="bar" title="Predicted appeal (1-100): ${p.score.toFixed(0)}, usually within about 13 points"><i style="width:${w}%"></i></div>
        <span class="muted">Appeal rank ${rank.get(p.id)} of ${kept.length}</span>
        <div class="row">${p === cover ? "" : '<button class="btn small" data-act="cover" type="button">Make cover</button>'}<button class="btn small" data-act="remove" type="button">Remove</button></div>`;
    }
    const tag = p === cover && kept.length ? '<span class="tag">Cover</span>' : "";
    const star = p === best && kept.length > 1 ? ' <b title="Our pick for the cover">★ best</b>' : "";
    return `<div class="ph ${p === cover ? "cover" : ""} ${p.status === "ask" && !p.keep ? "flagged" : ""}" data-id="${p.id}">${tag}${img}<div class="info">${info}${star}</div></div>`;
  }).join("");
  if (kept.length > 1 && best !== cover) $("#photo-grid").insertAdjacentHTML("beforeend",
    '<p class="small wide" style="grid-column:1/-1">★ marks the photo our model expects people to like most. Consider making it the cover.</p>');
}
$("#photo-grid").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-act]"); if (!b) return;
  const i = photos.findIndex((p) => p.id === b.closest(".ph").dataset.id); if (i < 0) return;
  const act = b.dataset.act;
  if (act === "remove") { photos[i].bitmap?.close?.(); photos.splice(i, 1); }
  if (act === "keep") photos[i].keep = true;
  if (act === "cover") photos.unshift(photos.splice(i, 1)[0]);
  renderPhotos();
});

// ---- check the listing ----
let lastCheck = null;
const pctOf = (raw, cal) => { let k = 0; while (k < cal.percentiles.length && cal.percentiles[k] <= raw) k++; return Math.max(0, Math.min(100, k - 1)); };
const tenthIdx = (raw, cal) => { let b = 0; while (b < 9 && raw >= cal.tenth_edges[b + 1]) b++; return b; };
const tenthOf = (raw, cal) => cal.tenths[tenthIdx(raw, cal)];
const patternOf = (cal, key, label) => cal.patterns[key].find((x) => x.label === label);

$("#pet-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const btn = $("#check-btn"); btn.disabled = true; $("#form-note").textContent = "Checking...";
  try {
    if (modelReady) await Promise.allSettled(photos.map((p) => p.job));  // quick once the model is in
    else if (photos.some((p) => p.status === "reading" || p.status === "checking")) toast("Photos still waiting for the photo model are left out of this check.", 5000);
    const [sc, cal] = await Promise.all([scorerP, calP]);
    const pet = readForm(), kept = keptPhotos();
    pet.PhotoAmt = kept.length;
    const res = sc.scorePet(pet, kept.map((p) => p.emb));
    let whatIf = null;
    if (kept.length > 1) {
      const best = kept.reduce((a, b) => (b.score > a.score ? b : a));
      if (best !== kept[0]) whatIf = { photo: best, res: sc.scorePet(pet, [best, ...kept.filter((p) => p !== best)].map((p) => p.emb)) };
    }
    lastCheck = { pet, res, kept, pct: pctOf(res.raw, cal), waited: tenthOf(res.raw, cal).waited_100_days_pct, since: $("#f-since").value };
    renderResult(pet, res, kept, whatIf, cal);
    $("#form-note").textContent = "";
  } catch (e) { console.error(e); $("#form-note").textContent = "Something went wrong: " + e.message; }
  finally { btn.disabled = false; }
});

function renderResult(pet, res, kept, whatIf, cal) {
  const p = pctOf(res.raw, cal), b = tenthIdx(res.raw, cal), t = cal.tenths[b], name = esc(pet.Name || "This pet");
  const maxW = Math.max(...cal.tenths.map((x) => x.waited_100_days_pct));
  const tips = [];
  const ph = (l) => patternOf(cal, "photos", l).waited_100_days_pct;
  if (kept.length === 0) tips.push(`Add photos: past listings with no photos waited 100+ days ${ph("0")}% of the time, with 3-5 photos ${ph("3-5")}%.`);
  else if (kept.length < 3) tips.push(`Add a few more photos: ${ph("1-2")}% of past listings with 1-2 photos waited 100+ days, ${ph("3-5")}% with 3-5, ${ph("6+")}% with 6 or more.`);
  const words = pet.Description.split(/\s+/).filter(Boolean).length;
  const dw = (l) => patternOf(cal, "description_words", l).waited_100_days_pct;
  if (words < 20) tips.push(`Write a little more about ${name}: listings under 20 words waited 100+ days ${dw("under 20")}% of the time, 60-149 words ${dw("60-149")}%.`);
  if (!pet.Name) tips.push(`Give a name: listings without one waited 100+ days ${patternOf(cal, "name", "no name").waited_100_days_pct}% of the time, with a name ${patternOf(cal, "name", "has a name").waited_100_days_pct}%.`);
  let whatIfHtml = "";
  if (whatIf) {
    const p2 = pctOf(whatIf.res.raw, cal);
    whatIfHtml = p - p2 >= 3
      ? `<p>Using your ★ best photo as the cover would move this listing from ${p}% to <b>${p2}%</b> on the scale above (model estimate).
         <button class="btn small" id="use-best" type="button">Make it the cover</button></p>`
      : `<p class="small muted">Swapping the cover to your ★ best photo barely changes this score (${p}% to ${p2}%). Pick the photo you like best.</p>`;
  }
  $("#result").innerHTML = `
    <h2>Result for ${name}</h2>
    <p>${res.needsHelp ? '<span class="badge help">Likely long wait</span>' : '<span class="badge calm">No long-wait flag</span>'}
      &nbsp;More likely to wait than <b>${p}%</b> of past listings.</p>
    <div class="tenths" role="img" aria-label="Ten groups of past listings, from quickest to slowest. This pet is in group ${b + 1}.">${cal.tenths.map((x, i) =>
      `<span class="${i === b ? "on" : ""}" style="--h:${Math.max(4, Math.round(100 * x.waited_100_days_pct / maxW))}%" title="${x.waited_100_days_pct}% still waiting after 100 days"></span>`).join("")}</div>
    <div class="tenths-axis"><span>likely to go fast</span><span>likely to wait</span></div>
    <p class="small muted">Each bar is a tenth of 14,993 past listings. Taller bar = more of them still waiting after 100 days.</p>
    <p>Of past listings that scored like this one, <b>${t.waited_100_days_pct}%</b> were still waiting after 100 days and
      <b>${t.adopted_within_month_pct}%</b> found a home within a month.</p>
    ${res.needsHelp ? `<p>Start a sponsor post for ${name} now, before the wait gets long.</p>` : ""}
    ${pet.Age <= 3 && !res.needsHelp ? `<p class="small warn">Kittens and puppies usually go fast, so the check rarely flags them, but it misses many young ones who do end up waiting. No flag does not mean safe.</p>` : ""}
    ${whatIfHtml}
    ${tips.length ? `<h3>Ideas from 14,993 past listings</h3><ul class="tips">${tips.map((x) => `<li>${x}</li>`).join("")}</ul>
      <p class="small muted">Patterns in past listings, not promises.</p>` : ""}
    <p class="row"><button class="${res.needsHelp ? "primary" : "btn"}" id="start-camp" type="button">Start a sponsor post for ${name}</button>
      <button class="btn" id="next-pet" type="button">Clear for the next pet</button></p>`;
  $("#result").classList.remove("hidden");
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
  $("#start-camp").onclick = startCampaign;
  $("#next-pet").onclick = clearForm;
  if ($("#use-best")) $("#use-best").onclick = () => { photos.unshift(photos.splice(photos.indexOf(whatIf.photo), 1)[0]); renderPhotos(); $("#check-btn").click(); };
}
function clearForm() {
  $("#pet-form").reset(); photos.forEach((p) => p.bitmap?.close?.()); photos.length = 0; renderPhotos();
  typeTouched = false; if (LABELS) fillBreeds(); $("#result").classList.add("hidden"); $("#form-note").textContent = ""; $("#f-since").value = todayISO(); scrollTo(0, 0);
}
function bitmapToDataURL(bmp, maxW, type = "image/jpeg", q = 0.85) {
  const w = Math.min(maxW, bmp.width), h = Math.round(w * bmp.height / bmp.width);
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.drawImage(bmp, 0, 0, w, h);
  return c.toDataURL(type, q);
}
async function startCampaign() {
  const { pet, res, kept, pct, waited, since } = lastCheck;
  const id = store.uid(), info = infoOf(pet);
  let coverId = null;
  if (kept[0]?.bitmap) {
    coverId = "cover:" + id;
    try { await store.putImage(coverId, bitmapToDataURL(kept[0].bitmap, 1080)); }
    catch { toast("Could not save the photo in this browser; it will be gone after you close the page.", 6000); }
  }
  const np = normPet({ id, name: pet.Name || "Unnamed friend", type: pet.Type, info, facts: facts(info), needsHelp: res.needsHelp,
    riskPct: pct, waited100: waited, createdAt: Date.now(), adopted: false, coverId, since: validDay(since) || todayISO(),
    items: defaultItems(), story: firstLine(pet.Description) }, costPD(), S.pets.map((x) => x.ref));
  S.pets.unshift(np); persist(); openId = id; showTab("campaigns");
  toast(np.items.length ? "Started. Change the list of what the money buys to your own items and prices." : "Started. Next: list what the money buys, with your own prices.", 6000);
}

// ---- bulk import: one spreadsheet + many photos (shelters with ready data) ----
const bulk = { csvText: null, csvName: "", files: [], parsed: null, match: null, results: null, running: false, stop: false, stopNow: null };
const isCSV = (f) => /\.(csv|tsv|txt)$/i.test(f.name) || /csv/.test(f.type);
const isImg = (f) => f.type.startsWith("image/") || /\.(jpe?g|png|webp|gif|bmp|avif|heic|heif)$/i.test(f.name);
const blobToDataURL = (b) => new Promise((r) => { const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(b); });
function bitmapToBlob(bmp, maxW, type = "image/jpeg", q = 0.85) {
  const w = Math.min(maxW, bmp.width), h = Math.round(w * bmp.height / bmp.width);
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"); g.imageSmoothingQuality = "high"; g.drawImage(bmp, 0, 0, w, h);
  return canvasToBlob(c, type, q);
}
// short words for the results table
const issueOf = (r) => (r.err ? "could not open" : !r.problem ? null : r.check.blank ? "blank"
  : r.checks?.kindSure && r.checks.kind === "fake_pet" ? "not a real photo" : r.checks?.kindSure && r.checks.kind === "other_animal" ? "other animal" : "no cat/dog seen");
const hintWords = (r) => [r.checks?.dark && "dark", r.checks?.blurry && !r.checks?.dark && "blurry", r.checks?.maybeAI && "may be AI-made"].filter(Boolean);

async function bulkAdd(fileList) {
  if (bulk.running) { toast("Please wait: still checking."); return; }
  const files = [...fileList], csv = files.find(isCSV);
  if (csv) { bulk.csvText = await csv.text(); bulk.csvName = csv.name; }
  const seen = new Set(bulk.files.map((f) => f.name + "|" + f.size));
  for (const f of files) if (!isCSV(f) && isImg(f) && f.size <= 25e6 && !seen.has(f.name + "|" + f.size)) bulk.files.push(f);
  if (bulk.files.length > 1500) { bulk.files.length = 1500; toast("Up to 1,500 photos at once."); }
  if (!csv && !bulk.files.length) { toast("Please choose a CSV file and photos."); return; }
  bulk.results = null;
  try { await labelsP; } catch { return; }
  bulkPreview();
}
function bulkPreview() {
  const out = $("#bulk-out");
  if (!bulk.csvText) { out.innerHTML = `<p class="small">${bulk.files.length} photo${bulk.files.length === 1 ? "" : "s"} chosen. Now choose the CSV file too.</p>`; return; }
  const P = rowsToPets(parseCSV(bulk.csvText), LABELS);
  if (P.pets.length > 200) { P.headerNotes.push(`Only the first 200 pets are used (the file has ${P.pets.length}).`); P.pets.length = 200; }
  bulk.parsed = P; bulk.match = matchPhotos(P.pets, bulk.files);
  const M = bulk.match, withPhotos = P.pets.filter((p) => M.byPet.get(p).length).length, un = M.unused;
  out.innerHTML = `<h3>${esc(bulk.csvName)}: ${P.pets.length} pet${P.pets.length === 1 ? "" : "s"}, ${bulk.files.length} photo${bulk.files.length === 1 ? "" : "s"}</h3>
    ${P.headerNotes.map((n) => `<p class="small warn">⚠ ${esc(n)}</p>`).join("")}
    ${M.dupNames.length ? `<p class="small warn">⚠ More than one pet is called ${esc(M.dupNames.join(", "))}: write their photo file names in the "photos" column, or give each an id.</p>` : ""}
    <p class="small">${withPhotos} of ${P.pets.length} pets have photos.
      ${un.length ? `<span class="warn">${un.length} photo${un.length === 1 ? "" : "s"} matched no pet: ${esc(un.slice(0, 8).map((f) => f.name).join(", "))}${un.length > 8 ? "…" : ""}</span>` : ""}
      You can add more photos now (choose or drop them again).</p>
    ${P.pets.length ? `<div class="scroll-x"><table class="mini bulk"><tr><th>Row</th><th>Name</th><th>Dog/cat</th><th>Age</th><th>Photos</th><th>Notes</th></tr>
      ${P.pets.map((p) => `<tr><td>${p.row}</td><td>${esc(p.Name || p.id)}</td><td>${p.Type === 1 ? "Dog" : p.Type === 2 ? "Cat" : "from photos"}</td>
        <td>${esc(ageText(p.Age))}</td><td>${M.byPet.get(p).length}</td><td class="small ${p.notes.length ? "warn" : "muted"}">${p.notes.length ? esc(p.notes.join("; ")) : "OK"}</td></tr>`).join("")}</table></div>
    <p class="row"><button class="primary" id="bulk-run" type="button">Check all ${P.pets.length} pets</button>
      <button class="btn small" id="bulk-clear" type="button">Start again</button></p>
    <p class="small muted">About 1 second per photo on a phone. The first time, the photo model downloads once.</p>` : ""}`;
  if ($("#bulk-run")) $("#bulk-run").onclick = bulkRun;
  if ($("#bulk-clear")) $("#bulk-clear").onclick = bulkClear;
}
function bulkClear() {
  if (bulk.running) { bulk.stop = true; bulk.stopNow?.(); }
  Object.assign(bulk, { csvText: null, csvName: "", files: [], parsed: null, match: null, results: null });
  $("#bulk-out").innerHTML = "";
}
async function bulkRun() {
  const P = bulk.parsed, M = bulk.match; if (!P || bulk.running) return;
  bulk.running = true; bulk.stop = false;
  const stopP = new Promise((r) => (bulk.stopNow = r));
  const total = P.pets.reduce((a, p) => a + M.byPet.get(p).length, 0);
  let done = 0;
  $("#bulk-out").innerHTML = `<p id="bulk-prog">Starting...</p><div class="progress"><i id="bulk-bar"></i></div>
    <p><button class="btn small" id="bulk-stop" type="button">Stop</button></p>`;
  $("#bulk-stop").onclick = () => { bulk.stop = true; bulk.stopNow(); };
  const prog = (t) => { const e = $("#bulk-prog"); if (e) e.textContent = t; };
  const results = [];
  try {
    const [sc, cal] = await Promise.all([scorerP, calP]);
    if (total) {
      ensureModel();
      if (!modelReady) prog('Waiting for the photo model (download progress is under "1. Photos" below)...');
      await Promise.race([modelGate, stopP]);
    }
    for (const pet of P.pets) {
      if (bulk.stop) break;
      const files = M.byPet.get(pet), ph = [];
      let best = null;
      for (const f of files) {
        if (bulk.stop) break;
        prog(`Pet ${results.length + 1} of ${P.pets.length} (${pet.Name || pet.id}): photo ${ph.length + 1} of ${files.length}`);
        const r = { name: f.name };
        let prep = null;
        await (queue = queue.then(async () => {  // same queue as single photos: the model runs one photo at a time
          try {
            prep = await preparePhoto(f);
            const emb = await embedPhoto(prep.x);
            Object.assign(r, { emb, score: sc.photoScore(emb), check: sc.petCheck(emb, prep.greySpread), checks: sc.photoChecks(emb, prep.look) });
            r.problem = photoProblem(r);
          } catch (e) { r.err = true; console.warn(f.name, e); }
        }));
        if (prep && !r.err && !r.problem && (!best || r.score > best.score)) { best?.bitmap?.close?.(); best = { bitmap: prep.bitmap, score: r.score, thumb: prep.thumb }; }
        else prep?.bitmap?.close?.();
        ph.push(r); done++;
        const bar = $("#bulk-bar"); if (bar) bar.style.width = `${Math.round(100 * done / total)}%`;
      }
      if (bulk.stop) { best?.bitmap?.close?.(); break; }
      const kept = ph.filter((r) => r.emb && !r.problem).sort((a, b) => b.score - a.score);  // best photo first: it becomes the cover
      if (!pet.Type) {
        const kinds = kept.map((r) => r.check.kind).filter((k) => k !== "unsure"), dogs = kinds.filter((k) => k === "dog").length;
        pet.Type = kinds.length && dogs * 2 < kinds.length ? 2 : 1; pet.setBreeds(pet.Type);
        if (kinds.length) pet.typeGuessed = true; else pet.typeUnknown = true;  // no usable photo: scored as a dog, said so
      }
      const res = sc.scorePet({ ...pet, PhotoAmt: kept.length }, kept.map((r) => r.emb));
      let cover = null;
      if (best) { try { cover = await bitmapToBlob(best.bitmap, 1080); } catch { /* no cover */ } best.bitmap.close?.(); }
      const tips = [];
      if (!kept.length) tips.push("add photos"); else if (kept.length < 3) tips.push("add photos (3 or more)");
      if (pet.Description.split(/\s+/).filter(Boolean).length < 20) tips.push("write more (20+ words)");
      if (!pet.Name) tips.push("give a name");
      if (pet.typeUnknown) tips.push("say dog or cat");
      const issues = Object.entries([...ph.map(issueOf).filter(Boolean), ...ph.flatMap(hintWords)]
        .reduce((a, w) => ((a[w] = (a[w] || 0) + 1), a), {})).map(([w, n]) => `${n} ${w}`);
      results.push({ pet, res, pct: pctOf(res.raw, cal), waited: tenthOf(res.raw, cal).waited_100_days_pct, cover, thumb: best?.thumb || null, photos: ph.length, ok: kept.length, issues, tips, tick: res.needsHelp });
    }
  } catch (e) { console.error(e); toast("Something went wrong: " + e.message, 6000); }
  finally { bulk.running = false; }
  if (!results.length) { bulkPreview(); return; }
  bulk.results = results;
  if (bulk.stop) toast(`Stopped: ${results.length} of ${P.pets.length} pets checked.`);
  bulkResults();
}
function bulkResults() {
  const R = bulk.results, flagged = R.filter((r) => r.res.needsHelp).length;
  $("#bulk-out").innerHTML = `<h3>Checked ${R.length} pet${R.length === 1 ? "" : "s"}: ${flagged} likely to wait long</h3>
    <p class="small muted">"Likely long wait" = in the 20% of past listings most likely to wait 100+ days: patterns in past listings, not a judgement of the pet.
      The best photo of each pet became its cover.</p>
    <p class="row small"><button class="btn small" data-bk-tick="boost" type="button">Tick pets likely to wait long</button>
      <button class="btn small" data-bk-tick="all" type="button">Tick all</button><button class="btn small" data-bk-tick="none" type="button">Clear</button></p>
    <div class="scroll-x"><table class="mini bulk"><tr><th></th><th>Cover</th><th>Pet</th><th>Wait</th><th>Photos</th><th>To improve</th></tr>
    ${R.map((r, i) => `<tr><td><input type="checkbox" data-bk="${i}" ${r.tick || r.started ? "checked" : ""} ${r.started ? "disabled" : ""} aria-label="Start a campaign for ${esc(r.pet.Name || r.pet.id)}"></td>
      <td>${r.thumb ? `<img src="${r.thumb}" alt="">` : ""}</td>
      <td><b>${esc(r.pet.Name || r.pet.id)}</b><br><span class="small muted">${esc(facts(infoOf(r.pet)))}${r.pet.typeGuessed ? " (dog/cat from photos)" : r.pet.typeUnknown ? " (dog or cat not given: treated as a dog)" : ""}</span></td>
      <td>${r.res.needsHelp ? '<span class="badge help">Likely long wait</span>' : '<span class="small">No flag</span>'}<br><span class="small muted">more likely to wait than ${r.pct}% of past listings</span></td>
      <td class="small">${r.ok} of ${r.photos} usable${r.issues.length ? `<br><span class="warn">${esc(r.issues.join(", "))}</span>` : ""}</td>
      <td class="small">${r.started ? '<span class="ok">✓ campaign started</span>' : esc(r.tips.join(", ") || "-")}</td></tr>`).join("")}</table></div>
    <p class="row"><button class="primary" id="bk-start" type="button">Start sponsor posts for the ticked pets</button>
      <button class="btn small" id="bk-csv" type="button">Download results (CSV)</button><button class="btn small" id="bk-clear" type="button">Start again</button></p>`;
}
$("#bulk-out").addEventListener("change", (e) => { const i = e.target.dataset?.bk; if (i != null && bulk.results) bulk.results[i].tick = e.target.checked; });
$("#bulk-out").addEventListener("click", async (e) => {
  const R = bulk.results; if (!R) return;
  const t = e.target.closest("[data-bk-tick]")?.dataset.bkTick;
  if (t) { R.forEach((r) => (r.tick = t === "all" || (t === "boost" && r.res.needsHelp))); bulkResults(); return; }
  if (e.target.id === "bk-clear") return bulkClear();
  if (e.target.id === "bk-csv") return store.download("pets-checked.csv", store.toCSV(R.map((r) => ({
    row: r.pet.row, name: r.pet.Name || r.pet.id, dog_or_cat: r.pet.Type === 1 ? "dog" : "cat", likely_long_wait: r.res.needsHelp ? "yes" : "no",
    wait_percentile: r.pct, photos: r.photos, usable_photos: r.ok, photo_issues: r.issues.join("; "), to_improve: r.tips.join("; "),
    campaign_started: r.started ? "yes" : "no" })),
    ["row", "name", "dog_or_cat", "likely_long_wait", "wait_percentile", "photos", "usable_photos", "photo_issues", "to_improve", "campaign_started"]));
  if (e.target.id === "bk-start") {
    const todo = R.filter((r) => r.tick && !r.started);
    if (!todo.length) { toast("Tick at least one pet."); return; }
    e.target.disabled = true;
    let lost = 0;
    for (const r of [...todo].reverse()) {  // reverse: the first row ends up at the top of the list
      const id = store.uid(), info = infoOf(r.pet);
      let coverId = null;
      if (r.cover) { coverId = "cover:" + id; try { await store.putImage(coverId, await blobToDataURL(r.cover)); } catch { lost++; } }
      S.pets.unshift(normPet({ id, name: r.pet.Name || r.pet.id || "Unnamed friend", type: r.pet.Type, info, facts: facts(info), needsHelp: r.res.needsHelp,
        riskPct: r.pct, waited100: r.waited, createdAt: Date.now(), adopted: false, coverId, since: r.pet.since || todayISO(),
        items: defaultItems(), story: firstLine(r.pet.Description) }, costPD(), S.pets.map((x) => x.ref)));
      r.started = true;
    }
    persist(); bulkResults();
    toast(`Started ${todo.length} sponsor post${todo.length === 1 ? "" : "s"}: see the Pets waiting tab.${lost ? ` ${lost} photo(s) could not be saved in this browser.` : ""}`, 5000);
  }
});
$("#bulk-template").addEventListener("click", () => store.download("stillhere-pets-template.csv", templateCSV()));
$("#bulk-input").addEventListener("change", (e) => { bulkAdd(e.target.files); e.target.value = ""; });
$("#bulk-folder").addEventListener("change", (e) => { bulkAdd(e.target.files); e.target.value = ""; });
const bdrop = $("#bulk-drop");
["dragenter", "dragover"].forEach((ev) => bdrop.addEventListener(ev, (e) => { e.preventDefault(); bdrop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => bdrop.addEventListener(ev, (e) => { e.preventDefault(); bdrop.classList.remove("over"); }));
bdrop.addEventListener("drop", (e) => bulkAdd(e.dataTransfer.files));

// ---- pets waiting: the kennel card, the rescuer's tools under it, and the board (longest wait first) ----
let openId = null, giftPet = null, CAL = null, receiptFor = null;
calP.then((c) => (CAL = c)).catch(() => {});
const petGifts = (id) => store.counted(S).filter((g) => g.petId === id);
const raisedFor = (id) => petGifts(id).reduce((a, g) => a + g.amount, 0);
const dateText = (t, lang = "en") => new Date(t).toLocaleDateString(lang === "ms" ? "ms-MY" : "en-GB", { day: "numeric", month: "short", year: "numeric" });
const asOfFor = (p, lang) => { const t = Math.max(0, ...petGifts(p.id).map((g) => g.at)); return t ? dateText(t, lang) : ""; };
const factsOf = (p, lang = "en") => (p.info ? facts(p.info, lang) : p.facts);
const listFor = (p, lang) => { const P = progress(p, raisedFor(p.id)); return P.rows.length ? { rows: P.rows, goal: P.goal, raised: P.raised, asOf: asOfFor(p, lang) } : null; };
const howInfo = () => ({ qr: real() && store.images.has("qr"), payLink: S.shelter.payLink, payText: S.shelter.payText, handle: S.shelter.handle,
  shelter: S.shelter.name, tax: S.shelter.taxStatus });
const howFor = (p) => (p.sample ? { ...howInfo(), qr: false, payLink: "", payText: "" } : howInfo());  // the sample never shows real payment details
const simFor = (p) => !real() || !!p.sample;
const dayClass = (d) => (milestone(d) >= 90 ? " m90" : milestone(d) >= 60 ? " m60" : "");
const ago = (d) => (d === 0 ? "today" : d === 1 ? "yesterday" : `${d} days ago`);
const capBox = (l, text, rows = 11, extra = "", copy = "post") => `<div class="cap"><label class="f">${l === "en" ? "English" : "Bahasa Malaysia (please check the wording)"}
  <textarea rows="${rows}">${esc(text)}</textarea></label><p class="row"><button class="btn small" data-copy="${copy}" type="button">Copy</button>${extra}</p></div>`;
const newsText = (p, n) => ({
  days: () => `${p.name} has now been in your care for ${n.days} days. A new picture shows it.`,
  half: () => "Half the list is covered: post the progress.",
  almost: () => "85% or more is covered: post that it is nearly there.",
  funded: () => "The whole list is covered: post a thank-you.",
  item: () => `"${n.item.what}" is done: post it${n.item.receiptId ? " with the receipt" : ""}.`,
})[n.kind]();

function openFirst() { if (!S.pets.some((p) => p.id === openId)) openId = board(S.pets)[0]?.id || null; }
function boardHTML() {
  return board(S.pets).map((p) => {
    const c = coverOf(p), d = daysIn(p.since), L = listFor(p), nw = news(p, raisedFor(p.id));
    const day = p.adopted ? '<span class="kc-day home">Home</span>'
      : d != null ? `<span class="kc-day${dayClass(d)}">${d === 0 ? "New" : `${d} day${d === 1 ? "" : "s"}`}</span>` : "";
    const meta = p.adopted ? `Adopted${p.adoptedAt ? " " + dateText(p.adoptedAt) : ""}` : L ? `${fmtRM(L.raised)} of ${fmtRM(L.goal)}` : "No list yet";
    const note = p.adopted ? "" : !p.postedAt ? "Not posted yet" : nw.length ? "News to post" : "";
    return `<button class="kc${p.id === openId ? " on" : ""}${p.adopted ? " adopted" : ""}" data-id="${p.id}" type="button" aria-pressed="${p.id === openId}">
      ${c ? `<img src="${c}" alt="">` : `<span class="noimg" aria-hidden="true">${esc((p.name.trim()[0] || "?").toUpperCase())}</span>`}${day}
      <span class="kc-text"><span class="kc-name">${esc(p.name)}${p.sample ? ' <span class="small muted">(sample)</span>' : ""}</span>
      <span class="kc-meta">${meta}${!p.adopted && p.needsHelp ? " · likely long wait" : ""}</span>${note ? `<span class="kc-news">${note}</span>` : ""}</span></button>`;
  }).join("");
}
function renderCampaigns() {
  openFirst();
  $("#no-campaigns").classList.toggle("hidden", S.pets.length > 0);
  $("#board-title").classList.toggle("hidden", S.pets.length < 2);
  $("#campaign-list").classList.toggle("hidden", S.pets.length < 2);
  $("#campaign-list").innerHTML = boardHTML();
  const p = S.pets.find((x) => x.id === openId);
  $("#campaign-view").innerHTML = p ? campaignHTML(p) : "";
  renderMulti();
}
function renderBoardOnly() { $("#campaign-list").innerHTML = boardHTML(); const p = S.pets.find((x) => x.id === openId); if (p && $("[data-remind]")) $("[data-remind]").innerHTML = remindHTML(p); }

// ---- several pets at once: one group picture, one caption, all cards in a ZIP, or the phone's share sheet ----
const multiSel = new Set();
let multiFiles = null;
const canShareFiles = () => { try { return !!navigator.canShare?.({ files: [new File([""], "a.png", { type: "image/png" })] }); } catch { return false; } };
function renderMulti() {
  const pets = board(S.pets).filter((p) => !p.adopted);
  $("#multi-card").classList.toggle("hidden", pets.length < 2);
  for (const id of [...multiSel]) if (!pets.some((p) => p.id === id)) multiSel.delete(id);
  if (!$("#multi-lang").dataset.touched) $("#multi-lang").value = S.shelter.lang || "en";
  $("#multi-pick").innerHTML = pets.map((p) => { const c = coverOf(p), d = daysIn(p.since); return `<label><span class="row" style="gap:.3rem"><input type="checkbox" data-mp="${p.id}" ${multiSel.has(p.id) ? "checked" : ""}>
    <b>${esc(p.name)}</b></span>${c ? `<img src="${c}" alt="">` : '<img alt="">'}<span class="small muted">${d != null ? `${d} day${d === 1 ? "" : "s"} in care` : ""}${p.needsHelp ? `${d != null ? " · " : ""}likely long wait` : ""}</span></label>`; }).join("");
  $("#multi-share").classList.toggle("hidden", !canShareFiles());
}
const multiChosen = () => board(S.pets).filter((p) => multiSel.has(p.id) && !p.adopted);
const cardFor = (p, format, lang) => sponsorCard({ pet: { name: p.name, factsText: factsOf(p, lang) }, coverSrc: coverOf(p),
  qrSrc: real() && !p.sample ? store.images.get("qr") || null : null, shelter: { name: S.shelter.name, handle: S.shelter.handle },
  costPerDay: costPD(), simulated: simFor(p), format, lang, days: p.adopted ? null : daysIn(p.since), list: listFor(p, lang), ref: p.ref,
  qrPlaceholder: simFor(p) });
const captionFor = (p, lang) => sponsorCaption({ pet: p, how: howFor(p), cost: costPD(), lang, raised: raisedFor(p.id), asOf: asOfFor(p, lang), waited: waitedOf(p, CAL) });
$("#multi-lang").addEventListener("change", (e) => { e.target.dataset.touched = "1"; multiFiles = null; });
$("#multi-pick").addEventListener("change", (e) => { const id = e.target.dataset.mp; if (!id) return; e.target.checked ? multiSel.add(id) : multiSel.delete(id); multiFiles = null; });
$("#multi-card").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b || (!b.id.startsWith("multi-") && !b.dataset.multi)) return;
  const out = $("#multi-out"), lang = $("#multi-lang").value, cost = costPD();
  if (b.id === "multi-boost" || b.id === "multi-all" || b.id === "multi-none") {
    multiSel.clear(); multiFiles = null;
    if (b.id !== "multi-none") S.pets.filter((p) => !p.adopted && (b.id === "multi-all" || p.needsHelp)).forEach((p) => multiSel.add(p.id));
    renderMulti(); return;
  }
  const chosen = multiChosen();
  if (b.dataset.multi || b.id === "multi-caption") {
    if (chosen.length < 2) { toast("Tick at least 2 pets."); return; }
    if (chosen.length > 6 && b.dataset.multi) toast("One picture shows the 6 ticked pets who have waited longest.");
  } else if (!chosen.length) { toast("Tick at least one pet."); return; }
  const anySample = chosen.some((p) => p.sample);
  if (b.dataset.multi) {
    const fmt = b.dataset.multi, six = chosen.slice(0, 6);
    const c = await groupCard({ pets: six.map((p) => ({ name: p.name, factsText: factsOf(p, lang), coverSrc: coverOf(p), days: daysIn(p.since) })),
      qrSrc: real() && !anySample ? store.images.get("qr") || null : null, shelter: { name: S.shelter.name, handle: S.shelter.handle }, costPerDay: cost,
      simulated: !real() || anySample, qrPlaceholder: !real() || anySample, format: fmt, lang });
    const url = await canvasToBlobURL(c);
    out.innerHTML = `<img class="preview" style="max-width:${fmt === "story" ? 240 : 300}px" src="${url}" alt="Picture of ${six.length} pets">
      <br><a class="btn small" download="pets-${six.length}-${fmt}-${lang}.png" href="${url}">Download picture</a>`;
  } else if (b.id === "multi-caption") {
    out.innerHTML = ["en", "ms"].map((l) => capBox(l, groupCaption({ pets: chosen, how: anySample ? { ...howInfo(), qr: false, payLink: "", payText: "" } : howInfo(), cost, lang: l }), 12, "", "group")).join("");
  } else if (b.id === "multi-zip") {
    b.disabled = true;
    const ZMAX = 50;  // about 25 MB of cards: phones run out of memory with much more in one file
    if (chosen.length > ZMAX) toast(`One ZIP holds the first ${ZMAX} ticked pets. Untick them and make another ZIP for the rest.`, 6000);
    const zipPets = chosen.slice(0, ZMAX);
    try {
      const enc = new TextEncoder(), files = [], caps = [];
      for (const [i, p] of zipPets.entries()) {
        out.innerHTML = `<p class="small">Making cards: ${i + 1} of ${zipPets.length}...</p>`;
        for (const fmt of ["feed", "story"]) {
          const blob = await canvasToBlob(await cardFor(p, fmt, lang), "image/jpeg", 0.92);
          files.push({ name: `${String(i + 1).padStart(2, "0")}-${fileSafe(p.name)}-${fmt}.jpg`, data: new Uint8Array(await blob.arrayBuffer()) });
        }
        caps.push(`===== ${p.name} =====\n\n${captionFor(p, "en")}\n\n--- Bahasa Malaysia ---\n\n${captionFor(p, "ms")}\n`);
      }
      files.push({ name: "captions.txt", data: enc.encode("﻿" + caps.join("\n\n")) });
      store.download(`stillhere-cards-${todayISO()}.zip`, zipBlob(files));
      out.innerHTML = `<p class="small ok">✓ ZIP ready: ${zipPets.length} pet${zipPets.length === 1 ? "" : "s"}, a feed post (4:5) and a story (9:16) for each, plus captions.txt.</p>`;
    } catch (err) { console.error(err); out.innerHTML = `<p class="small warn">Could not make the ZIP: ${esc(err.message)}</p>`; }
    finally { b.disabled = false; }
  } else if (b.id === "multi-share") {
    if (!multiFiles) {  // make the pictures first; sharing needs a fresh tap
      b.disabled = true;
      const list = chosen.slice(0, 10); multiFiles = [];
      for (const [i, p] of list.entries()) {
        out.innerHTML = `<p class="small">Making cards: ${i + 1} of ${list.length}...</p>`;
        multiFiles.push(new File([await canvasToBlob(await cardFor(p, "feed", lang))], `${fileSafe(p.name)}.png`, { type: "image/png" }));
      }
      b.disabled = false;
      out.innerHTML = `<p class="small">${multiFiles.length} card${multiFiles.length === 1 ? "" : "s"} ready${chosen.length > 10 ? " (the first 10; use the ZIP for more)" : ""}. Press <b>Share the cards…</b> again to choose WhatsApp, Instagram or another app.</p>`;
      return;
    }
    try { await navigator.share({ files: multiFiles, title: S.shelter.name || "Pets waiting for a home" }); }
    catch (err) { if (err.name !== "AbortError") toast("This app could not take the pictures. Try the ZIP instead.", 5000); }
  }
});

function howToGiveHTML(p) {
  const qr = store.images.get("qr"), sh = S.shelter;
  if (!qr && !sh.payLink && !sh.payText)
    return '<p class="note">Add your DuitNow QR, payment link or bank details in the Shelter tab, so your cards and captions tell donors how to give.</p>';
  return `<div class="howto">${qr ? `<img class="qr" src="${qr}" alt="Payment QR code">` : ""}<div><b>How donors give</b>
    ${sh.payLink ? `<p><a href="${esc(sh.payLink)}" target="_blank" rel="noopener noreferrer">${esc(sh.payLink)}</a></p>` : ""}
    ${sh.payText ? `<p>${esc(sh.payText)}</p>` : ""}
    <p class="small">Payment reference: <b>${esc(p.ref)}</b></p>
    <p class="small muted">The money goes straight to you. When a gift with this reference reaches your bank, record it below.</p></div></div>`;
}
function giftRows(list, withPet) {
  if (!list.length) return '<p class="small muted">No gifts recorded yet.</p>';
  return `<table class="mini"><tr><th>Date</th>${withPet ? "<th>Pet</th>" : ""}<th>Amount</th><th>How</th><th>Name shown</th><th></th></tr>
    ${list.map((g) => `<tr><td>${new Date(g.at).toLocaleDateString()}</td>${withPet ? `<td>${esc(petLabel(g))}</td>` : ""}<td>${fmtRM(g.amount)}</td>
      <td>${esc(g.channel || (g.simulated ? "demo" : "-"))}</td><td>${esc(g.name || "-")}</td>
      <td><button class="btn small" data-delgift="${g.id}" type="button">Delete</button></td></tr>`).join("")}</table>`;
}
const petLabel = (g) => (g.petId === "general" ? "General fund" : S.pets.find((p) => p.id === g.petId)?.name || g.petName || "(deleted)");

function remindHTML(p) {
  if (p.adopted) return "";
  const P = progress(p, raisedFor(p.id)), ds = daysSincePost(p), nw = news(p, P.raised);
  if (!p.postedAt) return `<p class="note">Not posted yet. ${P.rows.length
    ? "Send the message to a few close supporters first (under Updates), then post the picture and caption."
    : "Add the list of what the money buys first, then post the picture and caption."}</p>`;
  if (nw.length) return `<div class="note"><b>News since your last post (${ago(ds)}):</b><ul class="small">${nw.map((n) => `<li>${esc(newsText(p, n))}</li>`).join("")}</ul></div>`;
  return `<p class="small muted">Last posted ${ago(ds)}. Nothing new since then: a post with news does more than asking again.</p>`;
}

function campaignHTML(p) {
  const nm = esc(p.name), c = coverOf(p), d = daysIn(p.since), raised = raisedFor(p.id), P = progress(p, raised), lang = S.shelter.lang || "en";
  const w = waitedOf(p, CAL), nxt = nextPet(S.pets, p.id);
  const day = p.adopted ? '<div class="k-day home"><b>Home</b><span>adopted</span></div>'
    : `<div class="k-day${dayClass(d ?? 0)}"><b>${d ?? "-"}</b><span>${d === 1 ? "day" : "days"} in care</span></div>`;
  const flag = p.needsHelp && !p.adopted ? `<p class="small"><span class="flag">Likely long wait</span>${w != null ? ` In past listings like this one, ${Math.round(w)} in 100 were still waiting after 100 days.` : ""}</p>` : "";
  const list = P.rows.length ? `<h3>What the money buys</h3>
    <ul class="k-list">${P.rows.map((r) => `<li class="${r.done ? "done" : r.covered ? "covered" : ""}"><span class="box" aria-hidden="true"></span>
      <span class="what">${esc(r.what)}</span><span class="rm">${fmtRM(r.rm)}</span>
      ${r.done ? `<span class="state">Done${r.receiptId ? ", receipt saved" : ""}</span>` : r.covered ? '<span class="state">Covered</span>'
        : r.got ? `<span class="state muted">${fmtRM(r.got)} so far</span>` : ""}</li>`).join("")}</ul>
    <div class="k-progress" role="img" aria-label="${Math.round(P.pct)}% of the list covered"><i style="width:${P.pct}%"></i></div>
    <p class="small">${raised ? `<b>${fmtRM(raised)}</b> of ${fmtRM(P.goal)} received${simFor(p) ? " (simulated)" : ""}, as of ${asOfFor(p)}.` : `${fmtRM(P.goal)} in total. Nothing received yet.`}
      ${P.extra ? `${fmtRM(P.extra)} more than the list needs: it goes to ${nxt ? esc(nxt.name) : "the next pet"}.` : ""}</p>
    <p class="small muted">If ${nm} is adopted first, or more comes in than the list needs, the rest goes to the pet who has waited longest${nxt ? ` (now ${esc(nxt.name)})` : ""}.</p>`
    : '<p class="note">No list yet. Add what the money buys below, with your own prices.</p>';
  const giving = p.adopted ? "" : !simFor(p) ? howToGiveHTML(p)
    : `<p class="small muted" style="margin-top:.8rem">Try a simulated gift (no money moves):</p>
       <div class="gifts">${[10, 30, 50].map((a) => `<button class="btn small" data-gift="${a}" type="button">RM ${a}</button>`).join("")}
       <button class="btn small" data-gift="0" type="button">Other amount</button></div>`;
  const adopted = p.adopted ? `<p class="note calm"><b>${nm} has gone home${p.adoptedAt ? ` (${dateText(p.adoptedAt)})` : ""}.</b>
    ${nxt ? `Money left from ${nm}'s list goes to ${esc(nxt.name)}, who has waited longest.` : ""}</p>` : "";

  const rows = p.items.map((it) => `<div class="irow" data-item="${it.id}">
      <input data-iwhat value="${esc(it.what)}" maxlength="60" aria-label="What it is" placeholder="What it is">
      <input data-irm type="number" min="0" max="100000" step="1" value="${it.rm || ""}" aria-label="Price in RM" placeholder="RM">
      <span class="iacts"><label><input type="checkbox" data-idone ${it.done ? "checked" : ""}> done</label>
        ${it.receiptId && store.images.get(it.receiptId) ? `<img class="receipt" src="${store.images.get(it.receiptId)}" alt="Receipt for ${esc(it.what)}"><button class="btn small" data-ireceipt-del type="button">Remove receipt</button>`
          : '<button class="btn small" data-ireceipt type="button">Add receipt photo</button>'}
        <button class="btn small" data-idel type="button">Remove</button></span></div>`).join("");
  const have = new Set(p.items.map((i) => i.what));
  const chips = ["Vaccines", "Deworming", "Spay / neuter", "Vet check", "Medicine", "Food, 1 month", "Litter, 1 month"]
    .filter((x) => !have.has(x)).map((x) => `<button data-iadd="${x}" type="button">+ ${x}</button>`).join("") + '<button data-iadd="" type="button">+ Something else</button>';
  const ups = [];
  if (!p.adopted && P.rows.length) ups.push('<button class="btn small" data-up="first" type="button">Message to close supporters</button>');
  const stageBtn = { half: "Halfway post", almost: "Nearly there post", funded: "List covered post" }[P.stage];  // only the stage it is at now
  if (!p.adopted && stageBtn) ups.push(`<button class="btn small" data-up="${P.stage}" type="button">${stageBtn}</button>`);
  for (const it of P.rows.filter((r) => r.done)) ups.push(`<button class="btn small" data-up="item" data-item-id="${it.id}" type="button">Done: ${esc(it.what)}</button>`);
  if (p.adopted) ups.push('<button class="btn small" data-up="adopted" type="button">Adopted post</button>');
  const langSel = `<select data-lang aria-label="Language of pictures and captions"><option value="en"${lang === "en" ? " selected" : ""}>English</option><option value="ms"${lang === "ms" ? " selected" : ""}>Bahasa Malaysia</option></select>`;

  return `<article class="kennel" aria-label="${nm}">
    ${c ? `<img class="k-photo" src="${c}" alt="${nm}">` : ""}
    <div class="k-head">${day}<div><h2>${nm}${p.sample ? ' <span class="small muted">(sample)</span>' : ""}</h2>
      <p class="muted small">${esc(factsOf(p))}</p>${flag}</div></div>
    <div class="k-body">
      ${p.story ? `<p class="k-story">${esc(p.story)}</p>` : ""}
      ${adopted}${p.adopted ? "" : list}${giving}
    </div>
    <section class="tools k-body">
      <h3>Details</h3>
      <div class="form-grid">
        <label class="f">In your care since<input type="date" data-since value="${p.since}" max="${todayISO()}"></label>
        <label class="f">Payment reference<input data-ref value="${esc(p.ref)}" maxlength="12"></label>
        <label class="f wide">One line about ${nm}, in your own words (goes on the posts)<input data-story value="${esc(p.story)}" maxlength="140"
          placeholder="e.g. Shy for a day, then follows you from room to room."></label>
      </div>
      <h3>What the money buys</h3>
      <p class="small muted">Use your own prices, from your vet's bill or a quote. Gifts fill the list from the top.</p>
      <div class="items-edit">${rows}</div>
      <div class="chips">${chips}</div>
      ${p.items.some((i) => i.receiptId) ? '<p class="small warn">Before you post a receipt, cover any phone number, IC number or home address on it.</p>' : ""}
      <h3>Posts</h3>
      <div data-remind>${remindHTML(p)}</div>
      <p class="row">${langSel}
        <button class="btn small" data-card="feed" type="button">Feed picture (4:5)</button>
        <button class="btn small" data-card="story" type="button">Story picture (9:16)</button>
        <button class="btn small" data-captions type="button">Captions</button>
        <button class="btn small" data-posted type="button">I posted it today</button></p>
      ${simFor(p) ? `<p class="small muted">${p.sample ? "Sample pictures" : "Demo pictures"} carry a DEMO stamp.${p.sample ? "" : " In real pilot mode your payment QR goes on the picture."}</p>` : ""}
      <div data-card-out></div><div data-cap-out></div>
      <h4>Updates</h4>
      <p class="row">${ups.join("") || '<span class="small muted">Updates appear here at 50% and 85% of the list, when an item is done, and when the pet is adopted.</span>'}</p>
      <div data-up-out></div>
      ${!simFor(p) ? `<h3>Gifts for ${nm}</h3><p><button class="primary small" data-record type="button">Record a gift for ${nm}</button></p>
        ${giftRows(S.gifts.filter((g) => g.petId === p.id && !g.simulated).sort((a, b) => b.at - a.at), false)}` : ""}
      <h3>Status</h3>
      <p class="row"><label class="small"><input type="checkbox" data-adopted ${p.adopted ? "checked" : ""}> ${nm} has been adopted</label>
        <button class="btn small" data-delete type="button">Delete ${nm}</button></p>
    </section></article>`;
}

const UPH = {
  en: { half: (n) => `Halfway there for ${n}`, almost: (n) => `Almost there for ${n}`, funded: (n) => `${n}'s list is covered. Thank you!`,
    item: (n, w) => `Done: ${w} for ${n}`, adopted: (n) => `${n} has gone home`, still: (t) => `Still needed: ${t}`,
    next: (x, d) => `Money left over goes to ${x}${d != null ? `, in our care for ${d} day${d === 1 ? "" : "s"}` : ""}.`, thanks: "Thank you to everyone who gave." },
  ms: { half: (n) => `Separuh jalan untuk ${n}`, almost: (n) => `Hampir cukup untuk ${n}`, funded: (n) => `Senarai ${n} sudah cukup. Terima kasih!`,
    item: (n, w) => `Selesai: ${w} untuk ${n}`, adopted: (n) => `${n} sudah pulang ke rumah baharu`, still: (t) => `Masih diperlukan: ${t}`,
    next: (x, d) => `Baki wang untuk ${x}${d != null ? `, ${d} hari dalam jagaan kami` : ""}.`, thanks: "Terima kasih kepada semua yang menderma." },
};
async function makeUpdate(p, kind, itemId, view) {
  const lang = $("[data-lang]", view).value, raised = raisedFor(p.id), nxt = nextPet(S.pets, p.id), P = progress(p, raised);
  const item = itemId ? p.items.find((i) => i.id === itemId) : null, receipt = item?.receiptId ? store.images.get(item.receiptId) || null : null;
  const args = { kind, pet: p, how: howFor(p), raised, next: nxt, item, receipt: !!receipt };
  const caps = ["en", "ms"].map((l) => [l, updateCaption({ ...args, asOf: asOfFor(p, l), lang: l })]);
  const out = $("[data-up-out]", view);
  if (kind === "first") {
    out.innerHTML = '<p class="small muted">Send this privately to a few people who already support you, before the public post. The first gifts help strangers trust the post.</p>'
      + caps.map(([l, t]) => capBox(l, t, 9, `<a class="btn small" href="https://wa.me/?text=${encodeURIComponent(t)}" target="_blank" rel="noopener noreferrer">Open in WhatsApp</a>`, "private")).join("");
    return;
  }
  const H = UPH[lang] || UPH.en, needed = P.needed.map((r) => `${r.what} (${fmtRM(r.rm - r.got)})`).join(", ");
  const dn = nxt ? daysIn(nxt.since) : null;
  const headline = kind === "item" ? H.item(p.name, item.what) : H[kind](p.name);
  const sub = kind === "half" || kind === "almost" ? (needed ? H.still(needed) : "")
    : kind === "item" ? (needed ? H.still(needed) : H.thanks) : nxt ? H.next(nxt.name, dn) : H.thanks;
  const c = await updateCard({ headline, sub, pet: { name: p.name }, coverSrc: coverOf(p), receiptSrc: kind === "item" ? receipt : null,
    list: ["half", "almost", "funded"].includes(kind) ? listFor(p, lang) : null, shelter: { name: S.shelter.name, handle: S.shelter.handle }, simulated: simFor(p), lang });
  const url = await canvasToBlobURL(c);
  out.innerHTML = `<img class="preview" style="max-width:300px" src="${url}" alt="Update picture"><br>
    <a class="btn small" data-dl data-dl-item="${itemId || ""}" download="update-${fileSafe(p.name)}-${kind}-${lang}.png" href="${url}">Download picture</a>
    ${receipt ? '<p class="small warn">Check the receipt for phone numbers, IC numbers or addresses before you post.</p>' : ""}`
    + caps.map(([l, t]) => capBox(l, t, 8)).join("");
}

$("#campaign-list").addEventListener("click", (e) => {
  const b = e.target.closest(".kc"); if (!b) return;
  openId = b.dataset.id; renderCampaigns(); $("#campaign-view").scrollIntoView({ behavior: "smooth" });
});
const posted = (p, item = null) => { markPosted(p, raisedFor(p.id), item); persist(); renderBoardOnly(); };
$("#campaign-view").addEventListener("click", async (e) => {
  const p = S.pets.find((x) => x.id === openId); if (!p) return;
  const view = $("#campaign-view"), t = e.target;
  const g = t.closest("[data-gift]");
  if (g) return openGift(p.id, Number(g.dataset.gift) || "");
  if (t.closest("[data-record]")) return openRecord(p.id);
  if (t.closest("[data-posted]")) { posted(p); toast("Marked as posted today."); return; }
  const dl = t.closest("[data-dl]"); if (dl) { posted(p, p.items.find((i) => i.id === dl.dataset.dlItem) || null); return; }
  if (t.closest("[data-delete]")) {
    if (!confirm(`Delete ${p.name}? Gifts recorded for ${p.name} stay in your records.`)) return;
    for (const id of [p.coverId, ...p.items.map((i) => i.receiptId)]) if (id) store.delImage(id).catch(() => {});
    S.pets = S.pets.filter((x) => x !== p); openId = null; persist(); renderCampaigns(); return;
  }
  const add = t.closest("[data-iadd]");
  if (add) {
    const it = { id: store.uid(), what: add.dataset.iadd, rm: null }; p.items.push(it); persist(); renderCampaigns();
    $(`[data-item="${it.id}"] ${it.what ? "[data-irm]" : "[data-iwhat]"}`)?.focus(); return;
  }
  const row = t.closest("[data-item]"), it = row && p.items.find((i) => i.id === row.dataset.item);
  if (it && t.closest("[data-idel]")) {
    if (it.receiptId) store.delImage(it.receiptId).catch(() => {});
    p.items = p.items.filter((i) => i !== it); persist(); renderCampaigns(); return;
  }
  if (it && t.closest("[data-ireceipt]")) { receiptFor = { petId: p.id, itemId: it.id }; $("#receipt-input").click(); return; }
  if (it && t.closest("[data-ireceipt-del]")) { store.delImage(it.receiptId).catch(() => {}); it.receiptId = null; persist(); renderCampaigns(); return; }
  const up = t.closest("[data-up]");
  if (up) return makeUpdate(p, up.dataset.up, up.dataset.itemId || null, view);
  const cardBtn = t.closest("[data-card]");
  if (cardBtn) {
    const fmt = cardBtn.dataset.card, lang = $("[data-lang]", view).value;
    const url = await canvasToBlobURL(await cardFor(p, fmt, lang));
    $("[data-card-out]", view).innerHTML = `<img class="preview" style="max-width:${fmt === "story" ? 240 : 300}px" src="${url}" alt="Sponsor picture for ${esc(p.name)}">
      <br><a class="btn small" data-dl download="sponsor-${fileSafe(p.name)}-${fmt}-${lang}.png" href="${url}">Download picture</a>
      ${real() && !p.sample && store.images.has("qr") ? '<span class="small muted"> Test-scan the QR on the downloaded picture before you post it.</span>' : ""}`;
  }
  if (t.closest("[data-captions]")) $("[data-cap-out]", view).innerHTML = ["en", "ms"].map((l) => capBox(l, captionFor(p, l), 14)).join("");
});
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) {
    copyText(b.closest(".cap").querySelector("textarea").value);
    const p = S.pets.find((x) => x.id === openId);
    if (p && b.dataset.copy === "post" && b.closest("#campaign-view")) posted(p);
  }
  const go = e.target.closest("[data-go]"); if (go) { e.preventDefault(); showTab(go.dataset.go); }
  const d = e.target.closest("[data-delgift]");
  if (d) {
    const gift = S.gifts.find((x) => x.id === d.dataset.delgift); if (!gift) return;
    if (!confirm(`Delete this gift of ${fmtRM(gift.amount)} (${new Date(gift.at).toLocaleDateString()})?`)) return;
    S.gifts = S.gifts.filter((x) => x !== gift); persist(); refresh();
  }
});
$("#campaign-view").addEventListener("change", (e) => {
  const p = S.pets.find((x) => x.id === openId); if (!p) return;
  const t = e.target, row = t.closest("[data-item]"), it = row && p.items.find((i) => i.id === row.dataset.item);
  if (t.matches("[data-adopted]")) { p.adopted = t.checked; p.adoptedAt = p.adopted ? Date.now() : null; if (p.adopted) toast(`${p.name} marked as adopted. Make the "Adopted" post under Updates.`, 5000); }
  else if (t.matches("[data-since]")) { if (/^\d{4}-\d{2}-\d{2}$/.test(t.value) && t.value <= todayISO()) p.since = t.value; else toast("Pick a date that is not in the future."); }
  else if (t.matches("[data-ref]")) { const r = cleanRef(t.value), others = S.pets.filter((x) => x !== p).map((x) => x.ref);
    p.ref = r && !others.includes(r) ? r : makeRef(r || p.name, others); if (p.ref !== r) toast(`Reference set to ${p.ref} (letters and numbers only, one per pet).`); }
  else if (t.matches("[data-story]")) p.story = t.value.trim().slice(0, 140);
  else if (it && t.matches("[data-iwhat]")) it.what = t.value.trim().slice(0, 60);
  else if (it && t.matches("[data-irm]")) { const v = Math.round(Number(t.value)); it.rm = v > 0 ? Math.min(100000, v) : null; }
  else if (it && t.matches("[data-idone]")) { it.done = t.checked; it.doneAt = it.done ? Date.now() : null; it.posted = false; }
  else return;
  persist(); renderCampaigns();
});
$("#receipt-input").addEventListener("change", async (e) => {
  const f = e.target.files[0]; e.target.value = "";
  const p = receiptFor && S.pets.find((x) => x.id === receiptFor.petId), it = p?.items.find((i) => i.id === receiptFor.itemId);
  receiptFor = null; if (!f || !it) return;
  try {
    const bmp = await createImageBitmap(f), id = "receipt:" + it.id;
    await store.putImage(id, bitmapToDataURL(bmp, 1200)); bmp.close?.();
    it.receiptId = id; if (!it.done) { it.done = true; it.doneAt = Date.now(); it.posted = false; }
    persist(); renderCampaigns(); toast("Receipt saved. Cover any phone or IC number on it before you post it.", 5000);
  } catch (err) { console.warn(err); toast("Could not read that picture. Try a JPEG or PNG photo of the receipt.", 6000); }
});
const refresh = () => { renderBanner(); if ($("#tab-campaigns").classList.contains("on")) renderCampaigns(); if ($("#tab-dash").classList.contains("on")) renderDash(); };

// ---- sample pet: shows the whole flow without a real pet. No photo, example prices, always marked as a sample ----
async function addSample() {
  const have = S.pets.find((p) => p.sample);
  if (have) { openId = have.id; showTab("campaigns"); return; }
  const info = { Type: 2, Age: 48, Gender: 2, breed: "Domestic Short Hair", Quantity: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2 };
  let needsHelp = false, pct = null, waited = null;
  try {
    const [sc, cal] = await Promise.all([scorerP, calP]);
    const res = sc.scorePet({ Type: 2, Name: "Kopi", Age: 48, Gender: 2, Breed1: 266, Breed2: 0, Color1: 6, Color2: 7, Color3: 0, MaturitySize: 2,
      FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0, State: 41326, VideoAmt: 0, PhotoAmt: 0,
      Description: "Kopi is a calm adult cat. She likes quiet rooms, a sunny window and a lap in the evening." }, []);
    needsHelp = res.needsHelp; pct = pctOf(res.raw, cal); waited = tenthOf(res.raw, cal).waited_100_days_pct;
  } catch (err) { console.warn(err); }
  const p = normPet({ id: store.uid(), sample: true, name: "Kopi", type: 2, info, facts: facts(info), needsHelp, riskPct: pct, waited100: waited,
    createdAt: Date.now(), adopted: false, coverId: null, since: isoDay(Date.now() - 47 * 864e5), story: "Calm, likes quiet rooms and a sunny window.",
    items: [{ id: store.uid(), what: "Spay", rm: 180 }, { id: store.uid(), what: "Vaccine booster", rm: 70 }, { id: store.uid(), what: "Food and litter, 1 month", rm: 120 }] },
  costPD(), S.pets.map((x) => x.ref));
  S.pets.push(p); persist(); openId = p.id; showTab("campaigns");
  toast("Sample pet added. The prices are examples: your own list uses your prices.", 5000);
}
$("#sample-btn").addEventListener("click", addSample);
$("#sample-link").addEventListener("click", (e) => { e.preventDefault(); addSample(); });

// ---- demo gift dialog (simulated payment) ----
function openGift(petId, amount) {
  giftPet = petId;
  $("#gd-title").textContent = "Give to " + (S.pets.find((p) => p.id === petId)?.name || "this pet");
  $("#gd-amount").value = amount; $("#gd-show").checked = false; $("#gd-name").value = ""; $("#gd-err").textContent = "";
  $("#gd-name-wrap").classList.add("hidden");
  $("#gift-dialog").showModal();
}
$("#gd-show").addEventListener("change", (e) => $("#gd-name-wrap").classList.toggle("hidden", !e.target.checked));
$("#gift-form").addEventListener("submit", (e) => {
  if (e.submitter?.value !== "ok") return;
  e.preventDefault();
  const amount = Math.round(Number($("#gd-amount").value) * 100) / 100;
  let name = null;
  if ($("#gd-show").checked) {
    const c = store.cleanName($("#gd-name").value);
    if (!c.ok) { $("#gd-err").textContent = "Sorry: " + c.why + "."; return; }
    if (!c.name) { $("#gd-err").textContent = "Type a name, or untick the box to give quietly."; return; }
    name = c.name;
  }
  const gift = { id: store.uid(), petId: giftPet, petName: S.pets.find((p) => p.id === giftPet)?.name, amount, at: Date.now(), name, simulated: true };
  const chk = store.checkGift(S, gift);
  if (!chk.allowed) { $("#gd-err").textContent = chk.reason; return; }
  gift.status = chk.review ? "review" : "ok"; gift.reviewReason = chk.reason || null;
  gift.donorKey = name ? "n:" + name.toLowerCase() : "a:" + gift.id;
  S.gifts.push(gift); persist(); $("#gift-dialog").close();
  toast(chk.review ? `Thank you! The shelter will check this gift first (${chk.reason}).` : "Thank you! (Simulated: no money moved.)");
  renderCampaigns();
});

// ---- record a real gift (real pilot mode) ----
function openRecord(petId) {
  $("#rc-pet").innerHTML = '<option value="general">General fund (no specific pet)</option>' +
    S.pets.map((p) => `<option value="${p.id}">${esc(p.name)}${p.adopted ? " (adopted)" : ""}</option>`).join("");
  $("#rc-pet").value = petId || "general";
  $("#rc-amount").value = ""; $("#rc-date").value = todayISO(); $("#rc-date").max = todayISO();
  $("#rc-show").checked = false; $("#rc-name").value = ""; $("#rc-note").value = ""; $("#rc-err").textContent = "";
  $("#rc-name-wrap").classList.add("hidden");
  $("#rec-dialog").showModal();
}
$("#rc-show").addEventListener("change", (e) => $("#rc-name-wrap").classList.toggle("hidden", !e.target.checked));
$("#rec-open").addEventListener("click", () => openRecord(null));
$("#rec-form").addEventListener("submit", (e) => {
  if (e.submitter?.value !== "ok") return;
  e.preventDefault();
  const err = (m) => { $("#rc-err").textContent = m; };
  const amount = Math.round(Number($("#rc-amount").value) * 100) / 100;
  if (!(amount > 0) || amount > 100000) return err("Amount must be between RM 0.01 and RM 100,000.");
  const day = $("#rc-date").value, at = day ? new Date(day + "T12:00:00").getTime() : NaN;
  if (!Number.isFinite(at)) return err("Please pick the date the gift arrived.");
  if (day > todayISO()) return err("The date cannot be in the future.");
  let name = null;
  if ($("#rc-show").checked) {
    const c = store.cleanName($("#rc-name").value);
    if (!c.ok) return err("Name: " + c.why + ".");
    if (!c.name) return err("Type the name the donor agreed to, or untick the box.");
    name = c.name;
  }
  const petId = $("#rc-pet").value, id = store.uid();
  S.gifts.push({ id, petId, petName: petId === "general" ? "General fund" : S.pets.find((p) => p.id === petId)?.name, amount, at, name,
    simulated: false, status: "ok", channel: $("#rc-channel").value, note: $("#rc-note").value.trim().slice(0, 120),
    donorKey: name ? "n:" + name.toLowerCase() : "a:" + id, recordedAt: Date.now() });
  persist(); $("#rec-dialog").close(); toast(`Saved: ${fmtRM(amount)} for ${petLabel(S.gifts.at(-1))}.`); refresh();
});

// ---- dashboard ----
async function renderDash() {
  const sh = S.shelter;
  $("#s-mode").value = S.mode; $("#s-name").value = sh.name || ""; $("#s-cost").value = sh.costPerDay ?? "";
  $("#s-handle").value = sh.handle || ""; $("#s-link").value = sh.payLink || ""; $("#s-paytext").value = sh.payText || "";
  $("#s-lang").value = sh.lang || "en"; $("#ty-lang").value = sh.lang || "en"; $("#s-tax").value = sh.taxStatus === "s44" ? "s44" : "none";
  $$(".real-only").forEach((el) => el.classList.toggle("hidden", !real()));
  await imagesP;
  const qr = store.images.get("qr");
  $("#qr-preview").innerHTML = qr ? `<img class="qr" src="${qr}" alt="Your payment QR"> <button class="btn small" id="qr-remove" type="button">Remove QR</button>` : "";
  if ($("#qr-remove")) $("#qr-remove").onclick = async () => { await store.delImage("qr").catch(() => {}); renderDash(); };
  const m = store.impact(S);
  $("#impact").innerHTML = `<div><b>${fmtRM(m.money)}</b>${real() ? "raised (gifts you recorded)" : "raised (simulated)"}</div>
    <div><b>${m.careDays == null ? "-" : Math.floor(m.careDays)}</b>${m.careDays == null ? "days of care (set cost per day)" : "days of food &amp; care funded"}</div>
    <div><b>${m.petsSponsored}</b>pets sponsored</div><div><b>${m.sponsoredAdopted}</b>sponsored pets marked adopted</div>
    <div><b>${m.gifts}</b>gifts from ${m.donors} donor${m.donors === 1 ? "" : "s"}</div>`;
  $("#impact-note").textContent = real()
    ? "Counts only gifts you recorded in real pilot mode, starting from 0. \"Adopted\" is what you mark; we do not claim the campaign caused it."
    : "Counts only entries made here, starting from 0. Gifts are simulated in this demo. \"Adopted\" is what you mark; we do not claim the campaign caused it.";
  const held = S.gifts.filter((g) => g.status === "review");
  $("#held").innerHTML = held.length ? `<h3>Held for your check (${held.length})</h3><table class="mini"><tr><th>When</th><th>Pet</th><th>Amount</th><th>Why held</th><th></th></tr>
    ${held.map((g) => `<tr><td>${new Date(g.at).toLocaleString()}</td><td>${esc(petLabel(g))}</td><td>${fmtRM(g.amount)}</td>
      <td>${esc(g.reviewReason)}</td><td><button class="btn small" data-ok="${g.id}" type="button">Count it</button> <button class="btn small" data-no="${g.id}" type="button">Reject</button></td></tr>`).join("")}</table>` : "";
  $("#recent-gifts").innerHTML = real() ? `<h3>Recorded gifts</h3>${giftRows(S.gifts.filter((g) => !g.simulated).sort((a, b) => b.at - a.at).slice(0, 30), true)}` : "";
  const fresh = S.pets.filter((p) => Date.now() - p.createdAt < 31 * 864e5);
  if (!$("#fc-listings").dataset.touched && fresh.length >= 3) $("#fc-listings").value = fresh.length;
  if (!$("#fc-flag").dataset.touched && S.pets.length >= 5) $("#fc-flag").value = Math.round(100 * S.pets.filter((p) => p.needsHelp).length / S.pets.length);
  const hist = monthlyHistory(store.counted(S));
  $("#fc-own").disabled = hist.length < 2; if (hist.length < 2) $("#fc-own").checked = false;
  const days = S.lastBackup ? Math.floor((Date.now() - S.lastBackup) / 864e5) : null;
  $("#backup-note").innerHTML = days == null ? (S.pets.length || S.gifts.length ? '<span class="warn">No backup yet.</span>' : "")
    : `Last backup: ${days === 0 ? "today" : days + " day" + (days === 1 ? "" : "s") + " ago"}${days >= 7 && real() ? ' <span class="warn">(time for a new one)</span>' : ""}.`;
}
$("#s-mode").addEventListener("change", (e) => {
  const want = e.target.value;
  if (want === "real") {
    const demoGifts = S.gifts.filter((g) => g.simulated).length;
    if (!confirm("Switch to real pilot mode?\n\nYou will record the gifts that really reach your QR, bank or link." +
      (demoGifts ? `\nThe ${demoGifts} simulated demo gift${demoGifts === 1 ? "" : "s"} will be deleted so your numbers start from 0.` : "") +
      "\nYour pets and campaigns are kept.")) { e.target.value = S.mode; return; }
    S.gifts = S.gifts.filter((g) => !g.simulated);
    navigator.storage?.persist?.().catch(() => {});  // ask the browser not to clear this site's data
  } else if (!confirm("Back to demo mode?\n\nYour recorded gifts are kept. The give buttons will make simulated gifts again.")) { e.target.value = S.mode; return; }
  S.mode = want; persist(); renderBanner(); renderDash();
});
$("#s-name").addEventListener("change", (e) => { S.shelter.name = e.target.value.trim().slice(0, 60); persist(); });
$("#s-cost").addEventListener("change", (e) => { const v = Number(e.target.value); S.shelter.costPerDay = v > 0 ? v : null; persist(); renderDash(); });
$("#s-handle").addEventListener("change", (e) => { S.shelter.handle = store.cleanHandle(e.target.value); e.target.value = S.shelter.handle; persist(); });
$("#s-link").addEventListener("change", (e) => {
  const u = store.cleanUrl(e.target.value);
  if (u === null) { toast("That does not look like a web link (it should start with https://)."); return; }
  S.shelter.payLink = u; e.target.value = u; persist();
});
$("#s-paytext").addEventListener("change", (e) => { S.shelter.payText = e.target.value.trim().slice(0, 120); persist(); });
$("#s-lang").addEventListener("change", (e) => { S.shelter.lang = e.target.value === "ms" ? "ms" : "en"; persist(); });
$("#s-tax").addEventListener("change", (e) => { S.shelter.taxStatus = e.target.value === "s44" ? "s44" : "none"; persist(); });
$("#s-qr").addEventListener("change", async (e) => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  try {
    const bmp = await createImageBitmap(f);
    await store.putImage("qr", bitmapToDataURL(bmp, 800, "image/png")); bmp.close?.();
    toast("QR saved. It will be printed on your sponsor cards.");
  } catch (err) { console.warn(err); toast("Could not read that picture. Try a PNG or JPEG of your QR.", 6000); }
  renderDash();
});
$("#held").addEventListener("click", (e) => {
  const id = e.target.dataset.ok || e.target.dataset.no; if (!id) return;
  const g = S.gifts.find((x) => x.id === id); if (!g) return;
  g.status = e.target.dataset.ok ? "ok" : "rejected"; persist(); renderDash();
});
$$("#fc-form input").forEach((i) => i.addEventListener("input", () => (i.dataset.touched = "1")));

$("#ty-make").addEventListener("click", async () => {
  const days = Number($("#ty-period").value), since = days ? Date.now() - days * 864e5 : 0, lang = $("#ty-lang").value;
  const period = days === 7 ? "week" : days === 31 ? "month" : "all";
  const ok = store.counted(S), inPeriod = ok.filter((g) => g.at >= since);
  if (!inPeriod.length) { $("#ty-out").innerHTML = '<p class="muted">No counted gifts in this period yet.</p>'; return; }
  const donors = new Map();
  for (const g of ok) {
    const d = donors.get(g.donorKey) || { name: g.name, count: 0, months: new Set() };
    d.count++; d.months.add(new Date(g.at).toISOString().slice(0, 7)); donors.set(g.donorKey, d);
  }
  const groups = { guardians: [], club: [], friends: [], anonymous: 0 };
  for (const k of new Set(inPeriod.map((g) => g.donorKey))) {
    const d = donors.get(k);
    if (!d.name) groups.anonymous++;
    else (d.months.size >= 3 ? groups.guardians : d.count >= 2 ? groups.club : groups.friends).push(d.name);
  }
  const cost = Number(S.shelter.costPerDay) || 0, money = inPeriod.reduce((a, g) => a + g.amount, 0);
  const careDays = cost ? money / cost : null, pets = new Set(inPeriod.map((g) => g.petId).filter((id) => id !== "general")).size;
  const c = await thankYouPost({ shelter: S.shelter.name, handle: S.shelter.handle, period, groups, careDays, pets,
    simulated: inPeriod.some((g) => g.simulated), qrSrc: real() ? store.images.get("qr") || null : null, lang });
  const url = await canvasToBlobURL(c), how = howInfo();
  $("#ty-out").innerHTML = `<img class="preview" style="max-width:360px" src="${url}" alt="Thank-you post"><br>
    <a class="btn small" download="thank-you-${period}-${lang}.png" href="${url}">Download picture</a>
    ${["en", "ms"].map((l) => `<div class="cap"><label class="f">Caption, ${l === "en" ? "English" : "Bahasa Malaysia (please check the wording)"}
      <textarea rows="8">${esc(thankCaption({ shelter: S.shelter.name, period, careDays, pets, how, lang: l }))}</textarea></label>
      <button class="btn small" data-copy type="button">Copy</button></div>`).join("")}`;
});

function chartSVG(curve, need) {
  const W = 600, H = 240, P = 20, TOP = 46, max = Math.max(need || 0, ...curve.map((c) => c.p90)) * 1.05 || 1;
  const x = (i) => P + (W - P - 20) * (i + 0.5) / curve.length, y = (v) => H - 25 - (H - 25 - TOP) * v / max;
  const band = curve.map((c, i) => `${x(i)},${y(c.p90)}`).join(" ") + " " + [...curve].reverse().map((c, i) => `${x(curve.length - 1 - i)},${y(c.p10)}`).join(" ");
  const line = curve.map((c, i) => `${x(i)},${y(c.p50)}`).join(" ");
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Money raised over the next ${curve.length} months">
    <polygon points="${band}" fill="#f6c9b6"/><polyline points="${line}" fill="none" stroke="#e4572e" stroke-width="3"/>
    ${need ? `<line x1="${P}" x2="${W - 10}" y1="${y(need)}" y2="${y(need)}" stroke="#1d2b36" stroke-dasharray="6 5"/><text x="${P + 4}" y="${y(need) - 6}" font-size="13">care needed ${fmtRM(need)}</text>` : ""}
    ${curve.map((c, i) => `<text x="${x(i)}" y="${H - 6}" font-size="12" text-anchor="middle">${i + 1}</text>`).join("")}
    <text x="${P}" y="14" font-size="12" fill="#5b6770">total raised by month (shaded: 1-in-10 low to 1-in-10 high; line: middle). Month:</text></svg>`;
}
$("#fc-run").addEventListener("click", () => {
  const v = (id) => Number($(id).value) || 0, cost = Number(S.shelter.costPerDay) || 0;
  const rng = (a, b) => [Math.min(v(a), v(b)), Math.max(v(a), v(b))];
  const a = { months: 10, visitors: rng("#fc-vlo", "#fc-vhi"), giveShare: rng("#fc-slo", "#fc-shi").map((x) => x / 100), gift: rng("#fc-glo", "#fc-ghi"),
    listingsPerMonth: v("#fc-listings"), flaggedShare: v("#fc-flag") / 100, careDays: v("#fc-days"), costPerDay: cost };
  if (a.gift[0] < 1) a.gift[0] = 1;
  const hist = $("#fc-own").checked ? monthlyHistory(store.counted(S)) : null;
  const r = forecast(a, hist);
  $("#fc-out").innerHTML = `<p style="font-size:1.15rem"><b>At least ${fmtRM(Math.round(r.atLeast))}</b> over 10 months in 9 of 10 simulated futures
      <span class="muted">(likely ${fmtRM(Math.round(r.likelyLo))} to ${fmtRM(Math.round(r.likelyHi))}; based on ${esc(r.mode)})</span></p>
    <p>Pets likely to need sponsorship: about <b>${Math.round(r.petsToHelp)}</b>. ${cost ? `Their care: <b>${fmtRM(Math.round(r.need))}</b>; chance gifts cover it: <b>${Math.round(100 * r.chanceCovered)}%</b>.`
      : '<span class="warn">Set your cost per day above to compare with care needed.</span>'}</p>
    ${chartSVG(r.curve, cost ? Math.round(r.need) : 0)}
    <p class="small muted">Estimate only. The ranges above are guesses until you have your own months of gifts; then tick "use my own monthly history".</p>`;
});

// ---- data ----
$("#exp-gifts").addEventListener("click", () => store.download("gifts.csv", store.toCSV(S.gifts.map((g) => ({
  id: g.id, pet: petLabel(g), amount_rm: g.amount, date: new Date(g.at).toISOString().slice(0, 10), how: g.channel || "",
  name_shown_with_permission: g.name || "", status: g.status, simulated: g.simulated ? "yes" : "no", private_note: g.note || "" })),
  ["id", "pet", "amount_rm", "date", "how", "name_shown_with_permission", "status", "simulated", "private_note"])));
$("#exp-pets").addEventListener("click", () => store.download("pets.csv", store.toCSV(board(S.pets).map((p) => { const P = progress(p, raisedFor(p.id)); return {
  id: p.id, name: p.name, reference: p.ref, facts: factsOf(p), in_care_since: p.since, days_in_care: daysIn(p.since) ?? "",
  likely_long_wait: p.needsHelp ? "yes" : "no", risk_percentile: p.riskPct,
  list: P.rows.map((r) => `${r.what}: RM ${r.rm}${r.done ? " (done)" : ""}`).join("; "), list_total_rm: P.goal, raised_rm: P.raised,
  created: new Date(p.createdAt).toISOString().slice(0, 10), adopted: p.adopted ? "yes" : "no",
  adopted_on: p.adoptedAt ? new Date(p.adoptedAt).toISOString().slice(0, 10) : "", sample: p.sample ? "yes" : "" }; }),
  ["id", "name", "reference", "facts", "in_care_since", "days_in_care", "likely_long_wait", "risk_percentile", "list", "list_total_rm", "raised_rm",
    "created", "adopted", "adopted_on", "sample"])));
$("#backup").addEventListener("click", async () => {
  await imagesP;
  S.lastBackup = Date.now(); persist();
  store.download(`stillhere-backup-${todayISO()}.json`, store.backup(S), "application/json");
  renderDash();
});
$("#restore-file").addEventListener("change", async (e) => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return;
  try {
    const b = store.parseBackup(await f.text());
    if (!confirm(`Replace everything in this browser with this backup?\n\n${b.state.pets.length} pets, ${b.state.gifts.length} gifts, saved ${b.state.lastBackup ? new Date(b.state.lastBackup).toLocaleString() : "(date unknown)"}.`)) return;
    await store.clearImages().catch(() => {});
    for (const [k, v] of b.images) await store.putImage(k, v).catch(() => store.images.set(k, v));
    S = b.state; normAll(); openId = null; persist(); refresh(); toast("Backup restored.");
  } catch (err) { toast("Could not restore: " + err.message, 6000); }
});
$("#reset").addEventListener("click", async () => {
  if (!confirm("Delete all pets, campaigns, gifts, your QR and settings saved in this browser?\n\nThis cannot be undone. Download a backup first if you may need them.")) return;
  S = store.reset(); await store.clearImages().catch(() => {}); openId = null; refresh(); renderDash(); toast("Cleared.");
});

// ---- pilot feedback link (set in pilot.json by the project team) ----
pilotP.then((cfg) => {
  const u = store.cleanUrl(cfg.feedback_url || "");
  if (!u) return;
  $("#feedback").classList.remove("hidden");
  $("#feedback-link").href = u;
});

$("#f-since").value = todayISO(); $("#f-since").max = todayISO();
imagesP.then(() => { if ($("#tab-campaigns").classList.contains("on")) renderCampaigns(); });
renderBanner();
showTab(S.pets.length ? "campaigns" : "start");
window.__mp = { get state() { return S; }, scorerP, calP, photos, images: store.images };  // for testing in the console
