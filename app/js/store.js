// Everything the shelter enters stays in THIS browser: settings, pets and gifts in localStorage,
// photos and the payment QR in IndexedDB. No server, no donor data leaves the device.
// Two modes: "demo" (donor buttons are SIMULATED, entries marked simulated: true) and
// "real" (the shelter records gifts it really received through its own QR / bank / link). Apache-2.0.
const KEY = "marginal-paw-v1";
const blank = () => ({
  shelter: { name: "", costPerDay: null, handle: "", payLink: "", payText: "", lang: "en", taxStatus: "none" },
  mode: "demo", pets: [], gifts: [], version: 3,
});

export function load() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || "{}"), b = blank();
    return { ...b, ...s, shelter: { ...b.shelter, ...(s.shelter || {}) } };
  } catch { return blank(); }
}
export function save(s) {
  try { localStorage.setItem(KEY, JSON.stringify(s)); return true; } catch { return false; }  // full: caller warns
}
export function reset() { localStorage.removeItem(KEY); return blank(); }
export const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);

// ---- pictures (cover photos, payment QR) in IndexedDB; a copy in memory so pages render without waiting ----
export const images = new Map();
const DB = "marginal-paw-images", OS = "img";
let dbP = null;
function db() {
  if (!dbP) dbP = new Promise((ok, bad) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(OS);
    // let go if another tab deletes or upgrades the database (else that tab waits forever); reopen on next use
    r.onsuccess = () => { const d = r.result; d.onversionchange = () => { d.close(); dbP = null; }; ok(d); };
    r.onerror = () => bad(r.error);
  });
  return dbP;
}
const tx = async (mode, fn) => { const d = await db(); return new Promise((ok, bad) => {
  const t = d.transaction(OS, mode), req = fn(t.objectStore(OS));
  t.oncomplete = () => ok(req?.result); t.onerror = () => bad(t.error); t.onabort = () => bad(t.error);
}); };
export async function loadImages() {
  const d = await db();
  await new Promise((ok, bad) => {
    const cur = d.transaction(OS).objectStore(OS).openCursor();
    cur.onsuccess = () => { const c = cur.result; if (!c) return ok(); images.set(c.key, c.value); c.continue(); };
    cur.onerror = () => bad(cur.error);
  });
  return images;
}
export async function putImage(id, dataURL) { images.set(id, dataURL); await tx("readwrite", (s) => s.put(dataURL, id)); }
export async function delImage(id) { images.delete(id); await tx("readwrite", (s) => s.delete(id)); }
export async function clearImages() { images.clear(); await tx("readwrite", (s) => s.clear()); }

// ---- anti-abuse rules for the demo donor buttons (rules, not ML; listed in the writeup) ----
const BAD = ["fuck", "shit", "bitch", "bodoh", "babi", "sial", "anjing", "pukimak", "lancau", "cibai", "nazi", "scam"];
export function cleanName(raw) {
  const n = (raw || "").trim().replace(/\s+/g, " ").slice(0, 24);
  if (!n) return { ok: true, name: null };
  const low = n.toLowerCase();
  if (/https?:|www\.|\.com|@|\d{5,}/.test(low)) return { ok: false, why: "links, handles and phone numbers are not shown" };
  if (BAD.some((w) => low.includes(w))) return { ok: false, why: "that name cannot be shown" };
  if (!/\p{L}/u.test(n)) return { ok: false, why: "please use letters" };
  return { ok: true, name: n };
}

export const LIMITS = { perMinute: 3, maxGift: 1000, burstWindowMin: 10, burstCount: 8, sameNameInWindow: 3 };

// Returns { allowed, reason, review } for a new gift; review = held for the shelter to approve, not counted yet.
export function checkGift(state, gift, now = Date.now()) {
  if (!(gift.amount > 0)) return { allowed: false, reason: "amount must be above 0" };
  if (gift.amount > LIMITS.maxGift) return { allowed: false, reason: `demo limit is RM ${LIMITS.maxGift} per gift` };
  const recent = state.gifts.filter((g) => now - g.at < 60e3);
  if (recent.length >= LIMITS.perMinute) return { allowed: false, reason: "too many gifts in one minute, please wait" };
  const win = state.gifts.filter((g) => now - g.at < LIMITS.burstWindowMin * 60e3);
  const reasons = [];
  if (win.length + 1 >= LIMITS.burstCount) reasons.push(`${win.length + 1} gifts in ${LIMITS.burstWindowMin} minutes`);
  if (gift.name && win.filter((g) => g.name && g.name.toLowerCase() === gift.name.toLowerCase()).length + 1 >= LIMITS.sameNameInWindow)
    reasons.push("same name many times");
  if (gift.amount >= 500) reasons.push("large gift");
  return { allowed: true, review: reasons.length > 0, reason: reasons.join(", ") };
}

// counted = approved gifts; in real mode simulated demo gifts never count.
export const counted = (s) => s.gifts.filter((g) => g.status === "ok" && (s.mode !== "real" || !g.simulated));

export function impact(s) {
  const ok = counted(s);
  const money = ok.reduce((a, g) => a + g.amount, 0);
  const cpd = Number(s.shelter.costPerDay) || 0;
  const sponsored = new Set(ok.map((g) => g.petId).filter((id) => id && id !== "general"));
  return {
    money, gifts: ok.length, donors: new Set(ok.map((g) => g.donorKey)).size,
    careDays: cpd > 0 ? money / cpd : null,
    petsSponsored: sponsored.size,
    sponsoredAdopted: s.pets.filter((p) => sponsored.has(p.id) && p.adopted).length,
    held: s.gifts.filter((g) => g.status === "review").length,
  };
}

// ---- small input cleaners for the shelter's own settings ----
export function cleanUrl(raw) {
  let t = (raw || "").trim();
  if (!t) return "";
  if (!/^https?:\/\//i.test(t)) t = "https://" + t;
  try { const u = new URL(t); return (u.protocol === "https:" || u.protocol === "http:") && u.hostname.includes(".") && t.length <= 300 ? u.href : null; }
  catch { return null; }
}
export const cleanHandle = (raw) => (raw || "").trim().replace(/\s+/g, "").slice(0, 40);

// ---- backup: one JSON file with settings, pets, gifts and pictures ----
export function backup(s) {
  return JSON.stringify({ app: "marginal-paw", kind: "backup", savedAt: new Date().toISOString(), state: s, images: Object.fromEntries(images) });
}
export function parseBackup(text) {
  const b = JSON.parse(text);
  if (b?.app !== "marginal-paw" || b.kind !== "backup" || !b.state || !Array.isArray(b.state.pets) || !Array.isArray(b.state.gifts))
    throw new Error("this is not a StillHere backup file");
  const imgs = Object.entries(b.images || {}).filter(([k, v]) => typeof k === "string" && typeof v === "string" && v.startsWith("data:image/"));
  const base = blank();
  return { state: { ...base, ...b.state, shelter: { ...base.shelter, ...(b.state.shelter || {}) } }, images: imgs };
}

const csvCell = (v) => {
  let t = v == null ? "" : String(v);
  if (typeof v === "string" && /^[=+\-@\t\r]/.test(t)) t = "'" + t;  // stop spreadsheet formulas in typed text
  return /[",\n\r]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t;
};
export function toCSV(rows, cols) {
  return [cols.join(","), ...rows.map((r) => cols.map((c) => csvCell(r[c])).join(","))].join("\n");
}
export function download(name, text, type = "text/csv") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(text instanceof Blob ? text : new Blob([text], { type }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
