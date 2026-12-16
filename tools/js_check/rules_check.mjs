// Unit checks for the non-ML rules: donor name filter, gift limits / review flags, forecast sanity,
// pilot mode (demo gifts never count in real mode), settings cleaners, CSV safety, captions.
import { cleanName, checkGift, impact, counted, cleanUrl, cleanHandle, toCSV, parseBackup } from "../../app/js/store.js";
import { facts, sponsorCaption, thankCaption } from "../../app/js/captions.js";
import { forecast, monthlyHistory } from "../../app/js/forecast.js";
let bad = 0;
const t = (cond, msg) => { if (!cond) { bad++; console.log("FAIL", msg); } else console.log("ok  ", msg); };
t(cleanName("  Aisha  ").name === "Aisha", "name trimmed");
t(cleanName("").ok && cleanName("").name === null, "empty name = anonymous");
t(!cleanName("www.scam.com").ok, "links refused");
t(!cleanName("call 0123456789").ok, "phone numbers refused");
t(!cleanName("bodoh").ok, "rude word refused (Malay)");
t(!cleanName("12345").ok, "digits only refused");
t(cleanName("李小明").ok, "Chinese name allowed");
const now = 1_800_000_000_000, S = { gifts: [], pets: [], shelter: { costPerDay: 4 } };
t(!checkGift(S, { amount: 0 }, now).allowed, "zero amount refused");
t(!checkGift(S, { amount: 5000 }, now).allowed, "over demo limit refused");
t(checkGift(S, { amount: 600 }, now).review, "large gift held for review");
for (let i = 0; i < 3; i++) S.gifts.push({ amount: 10, at: now - 10e3, status: "ok", name: "Ali", petId: "p1", donorKey: "n:ali" });
t(!checkGift(S, { amount: 10 }, now).allowed, "4th gift in one minute refused");
t(checkGift(S, { amount: 10, name: "Ali" }, now + 61e3).review, "same name 4x in 10 min held");
S.gifts.push({ amount: 50, at: now, status: "review", petId: "p1", donorKey: "a:1" });
const m = impact(S);
t(m.money === 30 && m.held === 1 && m.careDays === 7.5, "held gifts not counted; care days = money / cost");
const a = { months: 10, visitors: [100, 400], giveShare: [0.01, 0.03], gift: [10, 30], listingsPerMonth: 10, flaggedShare: 0.2, careDays: 30, costPerDay: 4 };
const r = forecast(a);
const expMid = 250 * 0.02 * 20 * 10;  // visitors x share x gift x months at range centres
t(r.atLeast < r.median && r.median < r.curve[9].p90, "at-least < median < high");
t(Math.abs(r.median / expMid - 1) < 0.25, `median ${Math.round(r.median)} near the simple centre estimate ${expMid}`);
t(r.need === 2400 && Math.round(r.petsToHelp) === 20, "care need = 10 x 10 x 20% x 30 days x RM 4");
const r2 = forecast(a, [100, 120, 140]);
t(r2.atLeast >= 1000 && r2.curve[9].p90 <= 1400, "own-history mode stays inside 10 x min..max");
t(monthlyHistory([{ at: Date.UTC(2026, 0, 5), amount: 5 }, { at: Date.UTC(2026, 0, 9), amount: 7 }, { at: Date.UTC(2026, 1, 1), amount: 1 }]).join() === "12,1", "monthly history groups by month");
// ---- pilot mode ----
const P = { mode: "real", shelter: { costPerDay: 4 }, pets: [{ id: "p1", adopted: true }],
  gifts: [{ amount: 10, status: "ok", simulated: true, petId: "p1", donorKey: "a" }, { amount: 30, status: "ok", simulated: false, petId: "p1", donorKey: "b" },
          { amount: 50, status: "ok", simulated: false, petId: "general", donorKey: "b" }] };
t(counted(P).length === 2 && impact(P).money === 80, "real mode: simulated demo gifts never count");
t(impact(P).petsSponsored === 1 && impact(P).sponsoredAdopted === 1, "general-fund gifts are money, not a sponsored pet");
t(counted({ ...P, mode: "demo" }).length === 3, "demo mode counts demo gifts");
t(cleanUrl("example.org/give") === "https://example.org/give", "link without https gets https");
t(cleanUrl("javascript:alert(1)") === null && cleanUrl("data:text/html,hi") === null, "javascript: and data: links refused");
t(cleanUrl("") === "", "empty link allowed (optional)");
t(cleanHandle(" @happy tails ") === "@happytails", "handle: spaces removed");
const csv = toCSV([{ n: "=HYPERLINK(1)", m: 5, q: 'say "hi", ok' }], ["n", "m", "q"]);
t(csv.split("\n")[1] === `'=HYPERLINK(1),5,"say ""hi"", ok"`, "CSV: formulas defused, quotes escaped");
let threw = false; try { parseBackup('{"app":"x"}'); } catch { threw = true; }
t(threw, "restore refuses a file that is not a backup");
const pb = parseBackup(JSON.stringify({ app: "marginal-paw", kind: "backup", state: { pets: [], gifts: [] }, images: { qr: "javascript:x", c: "data:image/png;base64,AA" } }));
t(pb.images.length === 1 && pb.state.shelter.lang === "en", "restore keeps only image data and fills missing settings");
const info = { Type: 2, Age: 30, Gender: 2, breed: "Mixed Breed", Quantity: 1, Vaccinated: 1, Dewormed: 2, Sterilized: 1 };
t(facts(info) === "2.5 years · female mixed breed cat · vaccinated · spayed/neutered", "facts in English");
t(facts(info, "ms") === "2.5 tahun · kucing betina baka campuran · sudah divaksin · sudah disteril", "facts in Bahasa Malaysia");
const how = { qr: true, payLink: "https://example.org/g", payText: "", handle: "@x", shelter: "Happy Tails" };
const cap = sponsorCaption({ pet: { name: "Milo", type: 2, needsHelp: true, info }, how, cost: 4, lang: "en" });
t(cap.includes("RM 10 = 2.5 days") && cap.includes('"Milo" in the payment reference') && cap.includes('name on the payment screen is "Happy Tails"'), "caption: care days, reference, payee-name check");
t(!sponsorCaption({ pet: { name: "Milo", type: 2, info }, how: { ...how, qr: false, payLink: "" }, cost: 4 }).includes("payment screen"), "no payee check when there is nothing to pay into");
t(thankCaption({ shelter: "", period: "all", careDays: 22.9, pets: 0, how, lang: "en" }).includes("22 days of food & care for the pets in our care"), "thank-you: rounds down, general fund wording");
console.log(bad ? `${bad} FAILED` : "RULES VERIFIED"); process.exit(bad ? 1 : 0);
