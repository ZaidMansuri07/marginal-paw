// Campaign logic shared by the page, the picture cards and the captions. Pure functions: no page, no storage. Apache-2.0.
// A campaign is the rescuer's own list of what the money buys, with their own prices. Gifts fill the list
// in order; whatever is left after the list (or after the pet is adopted) goes to the pet who has waited longest.
import { uid } from "./store.js";

const DAY = 864e5;
const ISO = /^\d{4}-\d{2}-\d{2}$/;
export const isoDay = (t = Date.now()) => { const d = new Date(t); return new Date(d.getTime() - d.getTimezoneOffset() * 6e4).toISOString().slice(0, 10); };
const midnight = (y, m, d) => new Date(y, m - 1, d).getTime();

// Whole days since the pet came into care ("2026-11-01"). null when no date or a date in the future.
export function daysIn(since, now = Date.now()) {
  if (!ISO.test(since || "")) return null;
  const [y, m, d] = since.split("-").map(Number), t = new Date(now);
  const n = Math.round((midnight(t.getFullYear(), t.getMonth() + 1, t.getDate()) - midnight(y, m, d)) / DAY);
  return n >= 0 ? n : null;
}
export const milestone = (d) => (d >= 90 ? 90 : d >= 60 ? 60 : d >= 30 ? 30 : 0);

// Payment reference: short, plain letters and digits, so every bank app accepts it ("MILO", "MILO2").
export const cleanRef = (s) => String(s || "").normalize("NFKD").toUpperCase().replace(/[^A-Z0-9]/g, "").slice(0, 12);
export function makeRef(name, taken = []) {
  const base = cleanRef(name).slice(0, 10) || "PET", used = new Set(taken.map(cleanRef));
  if (!used.has(base)) return base;
  for (let i = 2; ; i++) { const r = base.slice(0, 10 - String(i).length) + i; if (!used.has(r)) return r; }
}

// Old campaigns (before the list existed) had a goal in days of care: turn it into one list item.
export function normPet(p, costPerDay, takenRefs = []) {
  if (!ISO.test(p.since || "")) p.since = isoDay(p.createdAt || Date.now());
  if (!Array.isArray(p.items)) p.items = costPerDay > 0 && p.goalDays > 0
    ? [{ id: uid(), what: `Food and care, ${p.goalDays} days`, rm: Math.round(p.goalDays * costPerDay) }] : [];
  if (!p.ref) p.ref = makeRef(p.name, takenRefs);
  if (typeof p.story !== "string") p.story = "";
  return p;
}

// Money fills the list from the top. An item the rescuer marked done counts as covered.
export function progress(pet, raised) {
  const items = (pet.items || []).filter((it) => it.rm > 0 && it.what);
  const goal = items.reduce((a, it) => a + it.rm, 0);
  let left = raised;
  const rows = items.map((it) => {
    const got = Math.min(left, it.rm); left -= got;
    return { ...it, got, covered: !!it.done || got >= it.rm - 1e-9 };
  });
  return { goal, raised, pct: goal ? Math.min(100, 100 * raised / goal) : 0, rows, extra: Math.max(0, raised - goal),
    needed: rows.filter((r) => !r.covered), stage: stageOf(goal, raised) };
}
// Post an update at 50%, 85% and when the list is covered (people give faster near a goal).
export function stageOf(goal, raised) {
  if (!goal) return "nolist";
  const p = 100 * raised / goal;
  return p >= 100 ? "funded" : p >= 85 ? "almost" : p >= 50 ? "half" : raised > 0 ? "started" : "new";
}

// Board: pets still waiting first, longest wait first; adopted pets last, newest adoption first.
export function board(pets, now = Date.now()) {
  return [...pets].sort((a, b) => (a.adopted - b.adopted)
    || (a.adopted ? (b.adoptedAt || 0) - (a.adoptedAt || 0) : (daysIn(b.since, now) ?? -1) - (daysIn(a.since, now) ?? -1)));
}
// Where leftover money goes: the other pet who has waited longest.
export const nextPet = (pets, exceptId, now = Date.now()) => board(pets.filter((p) => p.id !== exceptId && !p.adopted), now)[0] || null;

// Share of past listings like this one that waited 100+ days (from calibration.json). Old campaigns stored only
// the percentile, so use its tenth.
export function waitedOf(pet, cal) {
  if (Number.isFinite(pet.waited100)) return pet.waited100;
  if (!cal || !Number.isFinite(pet.riskPct)) return null;
  return cal.tenths[Math.min(9, Math.max(0, Math.floor(pet.riskPct / 10)))].waited_100_days_pct;
}

// Days since the last public post about this pet.
export const daysSincePost = (pet, now = Date.now()) => (pet.postedAt ? Math.floor((now - pet.postedAt) / DAY) : null);

// What is new since the last post: worth a post of its own. Asking the same people again with no news is not
// (studies found one reminder at most helps). Returns [{ kind: "days" | "half" | "almost" | "funded" | "item", days?, item? }].
const STAGES = ["nolist", "new", "started", "half", "almost", "funded"];
export function news(pet, raised, now = Date.now()) {
  if (pet.adopted || !pet.postedAt) return [];
  const out = [], m = milestone(daysIn(pet.since, now) ?? 0), st = progress(pet, raised).stage;
  if (m > (pet.postedMilestone || 0)) out.push({ kind: "days", days: m });
  if (STAGES.indexOf(st) >= 3 && STAGES.indexOf(st) > STAGES.indexOf(pet.postedStage || "new")) out.push({ kind: st });
  for (const it of pet.items || []) if (it.done && !it.posted) out.push({ kind: "item", item: it });
  return out;
}
// Call after a public post: everything shown on it counts as posted.
export function markPosted(pet, raised, item = null, now = Date.now()) {
  const st = progress(pet, raised).stage;
  pet.postedAt = now;
  if (STAGES.indexOf(st) > STAGES.indexOf(pet.postedStage || "new")) pet.postedStage = st;
  pet.postedMilestone = Math.max(pet.postedMilestone || 0, milestone(daysIn(pet.since, now) ?? 0));
  if (item) item.posted = true;
  return pet;
}
