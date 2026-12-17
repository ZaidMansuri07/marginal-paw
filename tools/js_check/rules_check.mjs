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
// ---- campaigns: days in care, references, the list, news since the last post ----
const { daysIn, milestone, makeRef, cleanRef, normPet, progress, board, nextPet, news, markPosted } = await import("../../app/js/campaign.js");
const { updateCaption, groupCaption } = await import("../../app/js/captions.js");
const { parseDate } = await import("../../app/js/bulk.js");
const NOW = new Date(2026, 11, 17, 15, 0).getTime();  // 17 Dec 2026, afternoon, local time
t(daysIn("2026-11-01", NOW) === 46 && daysIn("2026-12-17", NOW) === 0 && daysIn("2026-12-18", NOW) === null && daysIn("17/12/2026", NOW) === null, "days in care: whole days, no future or bad dates");
t(milestone(29) === 0 && milestone(30) === 30 && milestone(61) === 60 && milestone(200) === 90, "30/60/90 milestones");
t(makeRef("Milo") === "MILO" && makeRef("Milo", ["MILO"]) === "MILO2" && makeRef("Si Comel!", []) === "SICOMEL" && makeRef("", []) === "PET" && cleanRef("ab-c 1") === "ABC1", "payment references: plain, unique");
const old = normPet({ name: "Bella", goalDays: 30, createdAt: NOW }, 4, ["BELLA"]);
t(old.items.length === 1 && old.items[0].rm === 120 && old.ref === "BELLA2" && old.since === "2026-12-17" && old.story === "", "old campaigns get a list from their days-of-care goal");
const pet = { id: "a", name: "Kopi", type: 2, since: "2026-10-31", ref: "KOPI", story: "",
  items: [{ id: "1", what: "Spay", rm: 180 }, { id: "2", what: "Vaccine", rm: 70 }, { id: "3", what: "Food", rm: 120 }] };
const PR = progress(pet, 200);
t(PR.goal === 370 && PR.rows[0].covered && !PR.rows[1].covered && PR.rows[1].got === 20 && PR.stage === "half" && PR.needed.length === 2, "gifts fill the list from the top");
t(progress(pet, 0).stage === "new" && progress(pet, 320).stage === "almost" && progress(pet, 400).stage === "funded" && progress(pet, 400).extra === 30 && progress({ items: [] }, 50).stage === "nolist", "stages: 50%, 85%, covered, extra money");
const pets = [{ id: "x", since: "2026-12-01", adopted: false }, { id: "y", since: "2026-09-01", adopted: false }, { id: "z", since: "2026-01-01", adopted: true, adoptedAt: 5 }];
t(board(pets, NOW).map((p) => p.id).join("") === "yxz" && nextPet(pets, "y", NOW).id === "x", "board: longest wait first, adopted last; leftover goes to the next longest");
const q = structuredClone(pet);
t(news(q, 200, NOW).length === 0, "no news before the first post");
markPosted(q, 0, null, NOW - 20 * 864e5);  // posted 20 days ago, at 27 days in care, nothing given yet
const nw = news(q, 200, NOW).map((n) => n.kind);
t(nw.includes("days") && nw.includes("half") && !nw.includes("item"), "news: reached 30 days and half the list since the last post");
markPosted(q, 200, null, NOW); q.items[0].done = true;
t(news(q, 200, NOW).map((n) => n.kind).join() === "item", "news: a done item is news until it is posted");
const capK = sponsorCaption({ pet: { ...pet, info }, how, cost: 4, lang: "en", raised: 200, asOf: "15 Dec 2026", now: NOW });
t(capK.includes("in our care for 47 days") && capK.includes("• Spay: RM 180 (covered)") && capK.includes("RM 200 of RM 370 received so far (as of 15 Dec 2026)")
  && capK.includes('"KOPI" in the payment reference') && capK.includes("No platform takes a cut") && capK.includes("the rest goes to the pet who has waited longest"), "caption: days in care, list, progress, reference, no cut, leftover rule");
t(!capK.includes("RM 10 ="), "caption with a list does not also show days of care");
const capMs = sponsorCaption({ pet: { ...pet, info }, how, cost: 4, lang: "ms", raised: 0, now: NOW });
t(capMs.includes("47 hari dalam jagaan kami") && capMs.includes("Jumlah keseluruhan: RM 370") && !capMs.includes("diterima"), "Malay caption: days, total, no 'received' line at RM 0");
const stat = sponsorCaption({ pet: { ...pet, info, since: "2026-12-10", needsHelp: true }, how, cost: 4, waited: 69.3, now: NOW });
t(stat.includes("about 7 in 10 pets like Kopi") && !sponsorCaption({ pet: { ...pet, info, needsHelp: true }, how, cost: 4, waited: 69.3, now: NOW }).includes("in 10 pets like"),
  "past-listing number only while the pet is new (under 30 days)");
const nextP = { name: "Bella", since: "2026-08-01", ref: "BELLA" };
const upFirst = updateCaption({ kind: "first", pet, how, raised: 0, lang: "en", now: NOW });
t(upFirst.includes("raising RM 370 for Kopi") && upFirst.includes("Spay, Vaccine, Food") && upFirst.includes('"KOPI"') && !upFirst.includes("#") && !upFirst.includes("already in"), "update: message to close supporters (no hashtags)");
const upFirst2 = updateCaption({ kind: "first", pet, how, raised: 50, asOf: "15 Dec 2026", lang: "en", now: NOW });
t(upFirst2.includes("RM 50 is already in (as of 15 Dec 2026).") , "update: message to close supporters says what is already in");
const upHalf = updateCaption({ kind: "half", pet, how, raised: 200, asOf: "15 Dec 2026", lang: "en", now: NOW });
t(upHalf.includes("Halfway for Kopi: RM 200 of RM 370 received (as of 15 Dec 2026)") && upHalf.includes("Still needed: Vaccine (RM 50), Food (RM 120)"), "update: halfway with what is still needed");
const upAdopt = updateCaption({ kind: "adopted", pet, how, raised: 200, next: nextP, lang: "en", now: NOW });
t(upAdopt.includes("Kopi has gone home") && upAdopt.includes("now goes to Bella, who has been in our care for 138 days") && upAdopt.includes('"BELLA"'), "update: adopted, leftover goes to the next pet with its reference");
const upItem = updateCaption({ kind: "item", pet: { ...pet, items: pet.items.map((i) => ({ ...i, done: true })) }, how, raised: 370, item: pet.items[0], receipt: true, lang: "ms", now: NOW });
t(upItem.includes("Selesai: Spay untuk Kopi (RM 180). Resit ada dalam gambar.") && upItem.includes("Semua dalam senarai Kopi sudah selesai."), "update: item done with receipt, in Malay");
t(!/\n\n\n/.test(upFirst + upHalf + upAdopt + upItem), "updates have no empty gaps");
t(groupCaption({ pets: [{ ...pet, info }, { ...nextP, type: 1, info }], how, cost: 4, now: NOW }).includes("Kopi, 47 days in our care (reference KOPI)"), "group caption: days and reference per pet");
t(sponsorCaption({ pet: { ...pet, info }, how: { ...how, tax: "s44" }, cost: 4, now: NOW }).includes("LHDN section 44(6)") && !capK.includes("44(6)"), "tax line only when the shelter says it is approved");
t(parseDate("2/11/2026") === "2026-11-02" && parseDate("2026-11-02") === "2026-11-02" && parseDate("31/02/2026") === null && parseDate("1/1/2999") === null && parseDate("soon") === null, "CSV dates: day first, real past dates only");
console.log(bad ? `${bad} FAILED` : "RULES VERIFIED"); process.exit(bad ? 1 : 0);
