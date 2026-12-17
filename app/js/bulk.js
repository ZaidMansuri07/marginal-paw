// Bulk import for shelters: one spreadsheet (CSV) + many photos -> many listings at once.
// Plain parsing only; nothing leaves the browser. Also accepts PetFinder-style column names and codes. Apache-2.0.

// ---- CSV (RFC 4180: quotes, commas or semicolons, new lines inside quotes, Excel's BOM) ----
export function parseCSV(text) {
  text = String(text).replace(/^﻿/, "");
  const first = text.split(/\r?\n/, 1)[0] || "";
  const sep = (first.match(/;/g) || []).length > (first.match(/,/g) || []).length ? ";" : (first.includes("\t") && !first.includes(",") ? "\t" : ",");
  const rows = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) {
      if (ch === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; }
      else cell += ch;
    } else if (ch === '"' && cell === "") q = true;
    else if (ch === sep) { row.push(cell); cell = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(cell); cell = ""; if (row.some((c) => c.trim() !== "")) rows.push(row); row = [];
    } else cell += ch;
  }
  row.push(cell); if (row.some((c) => c.trim() !== "")) rows.push(row);
  return rows;
}

// column name -> our field (lower case, spaces/underscores removed)
const ALIAS = {
  name: "name", nama: "name", petname: "name",
  id: "id", petid: "id", ref: "id", reference: "id",
  type: "type", animal: "type", dogorcat: "type", jenis: "type",
  age: "age", agemonths: "age_months", ageinmonths: "age_months", umur: "age",
  gender: "gender", sex: "gender", jantina: "gender",
  breed: "breed", breed1: "breed", mainbreed: "breed", baka: "breed",
  breed2: "breed2", secondbreed: "breed2",
  color: "color1", colour: "color1", color1: "color1", colour1: "color1", maincolour: "color1", maincolor: "color1", warna: "color1",
  color2: "color2", colour2: "color2", color3: "color3", colour3: "color3",
  size: "size", maturitysize: "size", sizewhengrown: "size",
  fur: "fur", furlength: "fur",
  vaccinated: "vaccinated", dewormed: "dewormed", sterilized: "sterilized", sterilised: "sterilized", spayedneutered: "sterilized", neutered: "sterilized", spayed: "sterilized",
  health: "health", quantity: "quantity", howmany: "quantity", fee: "fee", feerm: "fee", adoptionfee: "fee",
  state: "state", negeri: "state", videos: "videos", videoamt: "videos",
  description: "description", desc: "description", about: "description", keterangan: "description",
  photos: "photos", photo: "photos", photofiles: "photos", images: "photos", gambar: "photos",
  incaresince: "since", since: "since", rescuedon: "since", rescuedate: "since", intake: "since", intakedate: "since", datein: "since", arrived: "since", tarikhmasuk: "since",
};
export const TEMPLATE_HEAD = ["name", "type", "age", "gender", "breed", "colour", "colour2", "size", "fur", "vaccinated", "dewormed",
  "spayed_neutered", "health", "quantity", "fee_rm", "state", "in_care_since", "description", "photos"];
export const TEMPLATE_ROWS = [
  ["Milo", "cat", "8 months", "male", "Domestic Short Hair", "Brown", "White", "medium", "short", "yes", "yes", "no", "healthy", "1", "0", "Selangor", "2026-11-02",
    "Calm, loves laps, good with other cats.", "milo1.jpg; milo2.jpg"],
  ["Bella", "dog", "2 years", "female", "Mixed Breed", "Black", "", "medium", "short", "yes", "yes", "yes", "healthy", "1", "50", "Kuala Lumpur", "15/09/2026",
    "Gentle and house-trained. Walks well on a leash.", ""],
];

const norm = (s) => String(s ?? "").trim().toLowerCase();
const key = (s) => norm(s).replace(/[\s_\-/().]+/g, "");
const isNum = (s) => /^\s*-?\d+(\.\d+)?\s*$/.test(String(s ?? ""));
const YES = /^(yes|y|ya|true|1|done|sudah)$/, NO = /^(no|n|tidak|false|2|belum|not yet)$/;
const tri = (v, notes, label) => {  // 1 yes, 2 no, 3 not sure
  const s = norm(v); if (!s) return 2;
  if (YES.test(s)) return 1; if (NO.test(s)) return 2; if (/^(3|not ?sure|unknown|tak pasti|\?)$/.test(s)) return 3;
  notes.push(`${label} "${v}" not understood: used "No"`); return 2;
};

export function parseAge(v, monthsCol) {
  if (monthsCol != null && isNum(monthsCol)) return Math.max(0, Math.round(Number(monthsCol)));
  const s = norm(v); if (!s) return null;
  if (isNum(s)) return Math.max(0, Math.round(Number(s)));  // a bare number is months (as in PetFinder data)
  let m = 0, hit = false;
  for (const [, n, u] of s.matchAll(/(\d+(?:[.,]\d+)?)\s*(years?|yrs?|y|tahun|thn|months?|mos?|m|bulan|bln|weeks?|wks?|w|minggu)\b/g)) {
    const x = Number(n.replace(",", ".")); hit = true;
    m += /^(y|yr|year|tahun|thn)/.test(u) ? 12 * x : /^(w|wk|week|minggu)/.test(u) ? x / 4.35 : x;
  }
  return hit ? Math.max(0, Math.round(m)) : null;
}

// "2026-11-02", "2/11/2026" or "2-11-2026" (day first, as in Malaysia) -> "2026-11-02"; null if not a real past date.
export function parseDate(v, today = new Date()) {
  const s = norm(v); if (!s) return null;
  let m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/), y, mo, d;
  if (m) [, y, mo, d] = m.map(Number);
  else if ((m = s.match(/^(\d{1,2})[\/.-](\d{1,2})[\/.-](\d{2}|\d{4})$/))) { [, d, mo, y] = m.map(Number); if (y < 100) y += 2000; }
  else return null;
  const t = new Date(y, mo - 1, d);
  if (t.getFullYear() !== y || t.getMonth() !== mo - 1 || t.getDate() !== d || t > today) return null;
  return `${y}-${String(mo).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
}

// rows: array of arrays (first = header). L: labels.json. Returns { pets: [...], headerNotes: [...] }
export function rowsToPets(rows, L) {
  if (rows.length < 2) return { pets: [], headerNotes: ["The file has no pet rows under the header."] };
  const head = rows[0].map((h) => ALIAS[key(h)] || null);
  const headerNotes = [];
  const unknown = rows[0].filter((h, i) => !head[i] && h.trim()); if (unknown.length) headerNotes.push(`Columns not used: ${unknown.join(", ")}`);
  if (!head.includes("name") && !head.includes("id")) headerNotes.push('No "name" column: pets are numbered instead.');
  const byName = (list, s) => list.find((x) => norm(x.name) === norm(s));
  const colorId = (v, notes, label, optional) => {
    if (!norm(v)) return optional ? 0 : 1;
    if (isNum(v)) return Math.min(7, Math.max(0, Number(v)));
    const s = norm(v).replace("grey", "gray").replace("hitam", "black").replace("putih", "white").replace("coklat", "brown").replace("kuning", "yellow");
    const c = byName(L.colors, s); if (c) return c.id;
    notes.push(`${label} "${v}" not in the list: ${optional ? "left out" : "used Black"}`); return optional ? 0 : 1;
  };
  const pets = rows.slice(1).map((r, i) => {
    const f = {}; head.forEach((h, j) => { if (h && f[h] == null) f[h] = (r[j] ?? "").trim(); });
    const notes = [];
    const t = norm(f.type);
    let Type = /^(1|dog|dogs|anjing|puppy|anak anjing)$/.test(t) ? 1 : /^(2|cat|cats|kucing|kitten|anak kucing)$/.test(t) ? 2 : null;
    const breedRaw = f.breed || "";
    const breedOf = (v, ty, second) => {
      if (!norm(v)) return second ? 0 : ty === 2 ? 266 : 307;
      if (isNum(v)) return Number(v);
      if (/^(mix|mixed|mixed breed|campur|kacukan)$/.test(norm(v))) return 307;
      const b = L.breeds.find((x) => norm(x.name) === norm(v) && (x.type === ty || x.type === 0 || !ty));
      if (b) return b.id;
      notes.push(`breed "${v}" not in our list: used "Other breed"`); return L.other_breed;
    };
    if (Type == null) {  // guess from the breed name, else ask
      const b = L.breeds.find((x) => norm(x.name) === norm(breedRaw) && x.type);
      Type = b ? b.type : null;
      if (Type == null) { notes.push(t ? `type "${f.type}" not understood: used Dog (or the photos' guess)` : "no dog/cat given: will use the photos' guess"); Type = 0; }
    }
    const age = parseAge(f.age, f.age_months);
    if (age == null) notes.push(f.age ? `age "${f.age}" not understood: used 12 months` : "no age: used 12 months");
    const g = norm(f.gender);
    const Gender = /^(1|m|male|jantan|boy)$/.test(g) ? 1 : /^(2|f|female|betina|girl)$/.test(g) ? 2 : /^(3|group|mixed|both|campur)$/.test(g) ? 3 : (notes.push(g ? `gender "${f.gender}" not understood: used Male` : "no gender: used Male"), 1);
    const sz = norm(f.size);
    const MaturitySize = isNum(sz) ? Math.min(4, Math.max(0, Number(sz))) : { small: 1, s: 1, kecil: 1, medium: 2, m: 2, sederhana: 2, large: 3, l: 3, besar: 3, "extra large": 4, xl: 4 }[sz] ?? 2;
    const fu = norm(f.fur);
    const FurLength = isNum(fu) ? Math.min(3, Math.max(0, Number(fu))) : { short: 1, pendek: 1, medium: 2, sederhana: 2, long: 3, panjang: 3 }[fu] ?? 1;
    const he = norm(f.health);
    const Health = isNum(he) ? Math.min(3, Math.max(1, Number(he))) : /serious|teruk/.test(he) ? 3 : /minor|injur|sakit/.test(he) ? 2 : 1;
    let State = 41326;
    if (norm(f.state)) {
      if (isNum(f.state)) State = Number(f.state);
      else { const st = L.states.find((x) => norm(x.name) === norm(f.state) || norm(x.name).replace(/\s/g, "") === norm(f.state).replace(/\s/g, "") || (norm(f.state) === "penang" && x.name === "Pulau Pinang") || (norm(f.state) === "kl" && x.name === "Kuala Lumpur"));
        if (st) State = st.id; else notes.push(`state "${f.state}" not in the list: used Selangor`); }
    }
    const numIn = (v, lo, hi, d) => (isNum(v) ? Math.min(hi, Math.max(lo, Number(v))) : d);
    const pet = {
      row: i + 2, id: f.id || "", Name: (f.name || "").slice(0, 40), Type, Age: age ?? 12, Gender,
      Breed1: 0, Breed2: 0, Color1: colorId(f.color1, notes, "colour", false), Color2: colorId(f.color2, notes, "colour 2", true),
      Color3: colorId(f.color3, notes, "colour 3", true), MaturitySize, FurLength,
      Vaccinated: tri(f.vaccinated, notes, "vaccinated"), Dewormed: tri(f.dewormed, notes, "dewormed"), Sterilized: tri(f.sterilized, notes, "spayed/neutered"),
      Health, Quantity: Math.round(numIn(f.quantity, 1, 20, 1)), Fee: numIn(f.fee, 0, 3000, 0), State, VideoAmt: Math.round(numIn(f.videos, 0, 10, 0)),
      Description: (f.description || "").slice(0, 6000),
      since: f.since ? (parseDate(f.since) || (notes.push(`in care since "${f.since}" not understood: used today`), null)) : null,
      photoNames: (f.photos || "").split(/[;|,\n]+/).map((s) => s.trim().split(/[\\/]/).pop()).filter(Boolean), notes,
    };
    pet._breedRaw = breedRaw; pet._breed2Raw = f.breed2 || "";
    pet.setBreeds = (ty) => { pet.Breed1 = breedOf(pet._breedRaw, ty, false); pet.Breed2 = breedOf(pet._breed2Raw, ty, true); };
    if (Type) pet.setBreeds(Type);
    if (!pet.Name && !pet.id) pet.Name = `Pet ${i + 1}`;
    return pet;
  });
  return { pets, headerNotes };
}

// Match photo files to pets: the "photos" column first, then files named after the pet's id or name
// ("Milo.jpg", "milo 2.jpg", "MILO_3.png", "PetID-1.jpg"). Returns { byPet: Map(pet -> [files]), unused: [files] }
const base = (n) => norm(n).replace(/\.[a-z0-9]+$/, "");
const slug = (s) => norm(s).normalize("NFKD").replace(/[^\p{L}\p{N}]+/gu, "");
export function matchPhotos(pets, files) {
  const left = new Set(files), byPet = new Map(pets.map((p) => [p, []]));
  const take = (p, f) => { if (left.has(f) && byPet.get(p).length < 12) { byPet.get(p).push(f); left.delete(f); } };
  const byFile = new Map(files.map((f) => [norm(f.name), f]));
  for (const p of pets) for (const n of p.photoNames) { const f = byFile.get(norm(n)); if (f) take(p, f); }
  const starts = (fileBase, k) => k && (fileBase === k || (fileBase.startsWith(k) && /^[^\p{L}\p{N}]/u.test(fileBase.slice(k.length))));
  for (const p of pets) {  // by id: "abc123-1.jpg"
    if (!p.id || byPet.get(p).length) continue;
    const k = norm(p.id);
    for (const f of [...left].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))) if (starts(base(f.name), k)) take(p, f);
  }
  // by name, only when the name is unique in the sheet. A whole-name match wins over a first-word match,
  // so "Hitam Putih.jpg" goes to a pet called "Hitam Putih" before one called "Hitam".
  const names = pets.map((p) => slug(p.Name)), dup = new Set(names.filter((n, i) => n && names.indexOf(n) !== i));
  const byKey = new Map();
  pets.forEach((p, i) => { if (names[i] && !dup.has(names[i]) && !byPet.get(p).length) byKey.set(names[i], p); });
  for (const f of [...left].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))) {
    const bs = base(f.name).replace(/[\s_\-.()]+/g, " ").trim();            // "Milo (2)" -> "milo 2"
    const core = slug(bs.replace(/[\s\d]+$/, "")), head = slug(bs.split(" ")[0].replace(/\d+$/, ""));
    const p = byKey.get(core) || byKey.get(head);                            // "milo2", "milo 3", "milo front"
    if (p) take(p, f);
  }
  const dupNames = [...new Set(pets.filter((p, i) => dup.has(names[i])).map((p) => p.Name))];
  return { byPet, unused: [...left], dupNames };
}

export function templateCSV() {
  const q = (s) => (/[",\n;]/.test(s) ? `"${String(s).replace(/"/g, '""')}"` : s);
  return "﻿" + [TEMPLATE_HEAD, ...TEMPLATE_ROWS].map((r) => r.map(q).join(",")).join("\r\n") + "\r\n";
}
