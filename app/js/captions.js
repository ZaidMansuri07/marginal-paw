// Ready-to-paste captions and messages in English and Bahasa Malaysia. Plain templates, no AI text generation.
// The Malay wording should be checked by a native speaker before wide use. Apache-2.0.
import { daysIn, progress } from "./campaign.js";

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const rm = (v) => "RM " + (Math.round(v * 100) / 100).toLocaleString("en-MY", { maximumFractionDigits: 2 });
export function ageText(m, lang = "en") {
  const y = +(m / 12).toFixed(1);
  if (lang === "ms") return m < 12 ? `${m} bulan` : `${y} tahun`;
  return m < 12 ? plural(m, "month") : plural(y, "year");
}

// info: { Type, Age, Gender, breed, Quantity, Vaccinated, Dewormed, Sterilized }
export function facts(info, lang = "en") {
  const ms = lang === "ms";
  const kind = info.Type === 1 ? (ms ? "anjing" : "dog") : (ms ? "kucing" : "cat");
  const breed = info.breed === "Mixed Breed" ? (ms ? "baka campuran" : "mixed breed")
    : !info.breed || info.breed === "Other breed" ? "" : info.breed;
  let who;
  if (info.Quantity > 1) who = ms ? `${info.Quantity} ekor ${kind}` : `group of ${info.Quantity} ${kind}s`;
  else if (ms) who = [kind, ["", "jantan", "betina", ""][info.Gender], breed].filter(Boolean).join(" ");
  else who = [["", "male", "female", ""][info.Gender], breed, kind].filter(Boolean).join(" ");
  const care = ms ? ["sudah divaksin", "sudah dinyahcacing", "sudah disteril"] : ["vaccinated", "dewormed", "spayed/neutered"];
  const done = [info.Vaccinated, info.Dewormed, info.Sterilized].map((v, i) => (v === 1 ? care[i] : null)).filter(Boolean);
  return [ageText(info.Age, lang), who, ...done].join(" · ");
}

const daysFor = (rm, cost) => Math.floor(10 * rm / cost) / 10;  // round DOWN: never overclaim
const TAGS = { 1: { en: "#dogsofmalaysia", ms: "#anjingmalaysia" }, 2: { en: "#catsofmalaysia", ms: "#kucingmalaysia" } };
const canPay = (how) => !!(how.qr || how.payLink || how.payText);

// how: { qr: bool, payLink, payText, handle, shelter (registered name the donor's bank app will show), tax }
function howLines(ref, how, ms) {
  const L = [];
  if (how.qr) L.push(ms ? "• Imbas kod QR dalam gambar (tangkap layar, kemudian pilih \"imbas dari galeri\" dalam aplikasi bank atau e-dompet anda)"
    : "• Scan the QR code in the picture (screenshot it, then choose \"scan from gallery\" in your bank or e-wallet app)");
  if (how.payLink) L.push(ms ? `• Atau guna pautan ini: ${how.payLink}` : `• Or use this link: ${how.payLink}`);
  if (how.payText) L.push(`• ${how.payText}`);
  if (!L.length) L.push(ms ? `• Hantar mesej kepada kami${how.handle ? " " + how.handle : ""} untuk cara menderma`
    : `• Send us a message${how.handle ? " " + how.handle : ""} to find out how to give`);
  if (ref) L.push(ms ? `Sila tulis "${ref}" sebagai rujukan bayaran.` : `Please write "${ref}" in the payment reference.`);
  if ((how.qr || how.payLink) && how.shelter)  // fake shelter QR codes are a known scam in Malaysia
    L.push(ms ? `Sebelum membayar, pastikan nama penerima pada skrin pembayaran ialah "${how.shelter}". Kami tidak akan meminta anda membayar melalui mesej peribadi.`
              : `Before you pay, check that the name on the payment screen is "${how.shelter}". We will never ask you to pay through a private message.`);
  if (canPay(how)) L.push(ms ? "Anda membayar terus kepada kami. Tiada platform yang mengambil potongan." : "You pay us directly. No platform takes a cut.");
  if (how.tax === "s44") L.push(ms ? "Kami boleh memberi resit untuk pelepasan cukai (LHDN seksyen 44(6))." : "We can give a receipt for tax relief (LHDN section 44(6)).");
  return L.join("\n");
}

function daysLine(n, d, ms) {
  if (d == null) return ms ? `${n} sedang mencari rumah.` : `${n} is looking for a home.`;
  if (d === 0) return ms ? `${n} baru tiba dalam jagaan kami hari ini.` : `${n} came into our care today.`;
  return ms ? `${n} sudah ${d} hari dalam jagaan kami dan masih menunggu rumah.` : `${n} has been in our care for ${plural(d, "day")} and is still waiting for a home.`;
}
const itemLines = (P, ms) => P.rows.map((r) => `• ${r.what}: ${rm(r.rm)}${r.done ? (ms ? " (sudah selesai)" : " (done)") : r.covered ? (ms ? " (sudah ditampung)" : " (covered)") : ""}`);
const neededText = (P) => P.needed.map((r) => `${r.what} (${rm(r.rm - r.got)})`).join(", ");
function moneyLine(P, asOf, ms) {
  if (!P.raised) return ms ? `Jumlah keseluruhan: ${rm(P.goal)}.` : `In total: ${rm(P.goal)}.`;
  return ms ? `${rm(P.raised)} daripada ${rm(P.goal)} sudah diterima${asOf ? ` (setakat ${asOf})` : ""}.`
    : `${rm(P.raised)} of ${rm(P.goal)} received so far${asOf ? ` (as of ${asOf})` : ""}.`;
}
const restLine = (n, ms) => (ms
  ? `Jika ${n} diadopsi dahulu, atau sumbangan melebihi senarai ini, bakinya untuk haiwan yang paling lama menunggu dalam jagaan kami.`
  : `If ${n} is adopted first, or more comes in than this list needs, the rest goes to the pet who has waited longest in our care.`);
function statLine(n, w, ms) {
  const k = Math.round(w / 10);
  return ms ? `Dalam iklan lama di Malaysia, kira-kira ${k} daripada 10 haiwan seperti ${n} masih menunggu rumah selepas 100 hari.`
    : `In past Malaysian listings, about ${k} in 10 pets like ${n} were still waiting for a home after 100 days.`;
}
const adoptLine = (n, how, ms) => (ms ? `Berminat untuk adopt ${n}? Hantar mesej kepada kami${how.handle ? " " + how.handle : ""}.`
  : `Want to adopt ${n}? Send us a message${how.handle ? " " + how.handle : ""}.`);
const tagsFor = (types, ms, lang) => `#adoptdontshop #adoptmalaysia ${[...types].map((t) => TAGS[t]?.[lang] || "").join(" ")} ${ms ? "#tajahaiwan" : "#sponsorapet"}`.replace(/\s+/g, " ").trim();

// pet: { name, type, needsHelp, info?, facts, since?, items?, ref?, story? }   cost: RM per day (0 = unknown)
// raised: gifts recorded for this pet. asOf: date text for "received so far". waited: % of similar past listings that waited 100+ days.
export function sponsorCaption({ pet, how, cost, lang = "en", raised = 0, asOf = "", waited = null, now = Date.now() }) {
  const ms = lang === "ms", n = pet.name, d = daysIn(pet.since, now), P = progress(pet, raised);
  const top = [daysLine(n, d, ms), pet.info ? facts(pet.info, lang) : pet.facts];
  if (pet.story) top.push(pet.story);
  // early on, the past-listings number says why to help now; later the real days in care say it better
  if (pet.needsHelp && waited >= 30 && (d == null || d < 30)) top.push(statLine(n, waited, ms));
  const money = P.rows.length ? [ms ? "Sumbangan anda untuk:" : "Your gift pays for:", ...itemLines(P, ms), moneyLine(P, asOf, ms)]
    : [cost > 0
      ? (ms ? `Sementara ${n} menunggu, sumbangan anda menampung makanan dan penjagaan: RM 10 = ${daysFor(10, cost)} hari.`
            : `While ${n} waits, your gift pays for food and care: RM 10 = ${plural(daysFor(10, cost), "day")}.`)
      : (ms ? `Setiap sumbangan untuk makanan dan penjagaan ${n} sementara menunggu rumah.` : `Every gift pays for ${n}'s food and care while ${n} waits for a home.`)];
  return [
    ...top, "", ...money, "",
    ms ? `Cara menaja ${n}:` : `How to give to ${n}:`, howLines(pet.ref || n, how, ms),
    ...(P.rows.length ? ["", restLine(n, ms)] : []), "",
    adoptLine(n, how, ms), "", tagsFor([pet.type], ms, lang),
  ].join("\n");
}

// One caption for several pets (the group card). pets: [{ name, type, info?, facts, since?, ref? }]
export function groupCaption({ pets, how, cost, lang = "en", now = Date.now() }) {
  const ms = lang === "ms";
  const lines = pets.map((p) => {
    const d = daysIn(p.since, now), f = p.info ? facts(p.info, lang) : p.facts;
    const head = d != null ? `${p.name}, ${ms ? `${d} hari dalam jagaan kami` : `${plural(d, "day")} in our care`}` : p.name;
    return `• ${head}${p.ref ? ` (${ms ? "rujukan" : "reference"} ${p.ref})` : ""}: ${f}`;
  });
  const pay = cost > 0
    ? (ms ? `Sumbangan anda menampung makanan dan penjagaan sementara mereka menunggu: RM 10 = ${daysFor(10, cost)} hari untuk seekor haiwan.`
          : `Your gift pays for food and care while they wait: RM 10 = ${plural(daysFor(10, cost), "day")} for one pet.`)
    : (ms ? "Setiap sumbangan untuk makanan dan penjagaan mereka sementara menunggu rumah." : "Every gift pays for their food and care while they wait for a home.");
  const ex = pets.find((p) => p.ref)?.ref;
  return [
    ms ? "Mereka masih menunggu rumah:" : "Still waiting for a home:", ...lines, "",
    pay, "",
    ms ? "Cara menaja:" : "How to give:", howLines("", how, ms),
    ...(canPay(how) ? [ms ? `Tulis rujukan haiwan yang anda pilih${ex ? `, contohnya ${ex}` : ""}.` : `Write the reference of the pet you choose${ex ? `, for example ${ex}` : ""}.`] : []), "",
    ms ? `Berminat untuk adopt? Hantar mesej kepada kami${how.handle ? " " + how.handle : ""}.` : `Want to adopt one of them? Send us a message${how.handle ? " " + how.handle : ""}.`,
    "", tagsFor(new Set(pets.map((p) => p.type)), ms, lang),
  ].join("\n");
}

// Updates while a campaign runs. kind: "first" (private message to close supporters before the public post),
// "half", "almost", "funded", "item" (something on the list is done), "adopted".
// next: the pet who has waited longest after this one ({ name, since, ref }) or null. item: the list item that is done.
export function updateCaption({ kind, pet, how, raised = 0, asOf = "", next = null, item = null, receipt = false, lang = "en", now = Date.now() }) {
  const ms = lang === "ms", n = pet.name, d = daysIn(pet.since, now), P = progress(pet, raised);
  const list = P.rows.map((r) => r.what).join(", ");
  const dn = next ? daysIn(next.since, now) : null;
  const nextLine = next ? (ms ? `Sumbangan baharu kini untuk ${next.name}${dn != null ? `, yang sudah ${dn} hari dalam jagaan kami` : ""}.`
    : `New gifts now go to ${next.name}${dn != null ? `, who has been in our care for ${plural(dn, "day")}` : ""}.`) : "";
  const still = P.needed.length ? (ms ? `Masih diperlukan: ${neededText(P)}.` : `Still needed: ${neededText(P)}.`) : "";
  const asOfT = asOf ? (ms ? ` (setakat ${asOf})` : ` (as of ${asOf})`) : "";
  const give = (ref) => ["", ms ? "Cara menderma:" : "How to give:", howLines(ref, how, ms)];
  let L;
  if (kind === "first") {
    L = [ms ? `Hai! Saya sedang mengumpul ${rm(P.goal)} untuk ${n}${d ? `, yang sudah ${d} hari dalam jagaan kami` : ""}. Wang ini untuk: ${list}.`
            : `Hi! I'm raising ${rm(P.goal)} for ${n}${d ? `, who has been in our care for ${plural(d, "day")}` : ""}. It pays for: ${list}.`,
      P.raised > 0 ? (ms ? `${rm(P.raised)} sudah diterima${asOfT}.` : `${rm(P.raised)} is already in${asOfT}.`) : "",
      ms ? "Saya hantar kepada beberapa orang dahulu sebelum saya muat naik secara umum, kerana sumbangan awal membuat orang lain lebih yakin. Berapa pun jumlahnya amat membantu."
         : "I'm sending this to a few people before I post it publicly, because the first gifts help strangers trust the post. Any amount helps.",
      ...give(pet.ref || n), "", ms ? "Terima kasih!" : "Thank you!"];
  } else if (kind === "half" || kind === "almost") {
    const head = kind === "half"
      ? (ms ? `Separuh jalan untuk ${n}: ${rm(P.raised)} daripada ${rm(P.goal)} sudah diterima${asOfT}.` : `Halfway for ${n}: ${rm(P.raised)} of ${rm(P.goal)} received${asOfT}.`)
      : (ms ? `Hampir cukup untuk ${n}: tinggal ${rm(Math.max(0, P.goal - P.raised))} sahaja${asOfT}.` : `Almost there for ${n}: ${rm(Math.max(0, P.goal - P.raised))} left${asOfT}.`);
    L = [head, still, ...give(pet.ref || n)];
  } else if (kind === "funded") {
    L = [ms ? `Senarai ${n} sudah cukup: ${rm(P.raised)} diterima. Terima kasih kepada semua yang menderma.` : `${n}'s list is covered: ${rm(P.raised)} received. Thank you to everyone who gave.`,
      ms ? "Kami akan kongsi resit apabila setiap perkara selesai." : "We will post the receipts as each item is done.",
      ...(next ? [nextLine, ...give(next.ref || next.name)] : [])];
  } else if (kind === "item") {
    const it = item || {};
    L = [ms ? `Selesai: ${it.what} untuk ${n} (${rm(it.rm || 0)}).${receipt ? " Resit ada dalam gambar." : ""}` : `Done: ${it.what} for ${n} (${rm(it.rm || 0)}).${receipt ? " The receipt is in the picture." : ""}`,
      ms ? "Terima kasih kepada semua yang menderma." : "Thank you to everyone who gave.",
      still || (P.rows.every((r) => r.done) ? (ms ? `Semua dalam senarai ${n} sudah selesai.` : `Everything on ${n}'s list is done.`) : ""),
      ...(P.needed.length ? give(pet.ref || n) : [])];
  } else if (kind === "adopted") {
    L = [ms ? `${n} sudah pulang ke rumah baharu! Terima kasih kepada semua yang membantu menjaga ${n}.` : `${n} has gone home! Thank you to everyone who helped with ${n}'s care.`,
      ...(next ? [ms ? `Baki wang untuk ${n} kini untuk ${next.name}${dn != null ? `, yang sudah ${dn} hari dalam jagaan kami` : ""}.`
                     : `Any money left from ${n}'s list now goes to ${next.name}${dn != null ? `, who has been in our care for ${plural(dn, "day")}` : ""}.`,
        ...give(next.ref || next.name)] : [])];
  } else throw new Error("unknown update: " + kind);
  L = L.filter((x, i) => x !== "" || (i > 0 && L[i - 1] !== ""));
  return (kind === "first" ? L : [...L, "", tagsFor([pet.type], ms, lang)]).join("\n").replace(/\n{3,}/g, "\n\n");  // no hashtags in a private message
}

// period: "week" | "month" | "all"
export function thankCaption({ shelter, period, careDays, pets, how, lang = "en" }) {
  const ms = lang === "ms";
  const P = ms ? { week: "Minggu ini", month: "Bulan ini", all: "Setakat ini" } : { week: "This week", month: "This month", all: "So far" };
  const d = careDays == null ? null : Math.floor(careDays);
  const who = ms ? (pets ? `${pets} ekor haiwan` : "haiwan dalam jagaan kami") : (pets ? plural(pets, "pet") : "the pets in our care");
  const line = d != null
    ? (ms ? `${P[period]}, anda menampung ${d} hari makanan & penjagaan untuk ${who}${shelter ? " di " + shelter : ""}.`
          : `${P[period]} you funded ${plural(d, "day")} of food & care for ${who}${shelter ? " at " + shelter : ""}.`)
    : (ms ? `${P[period]}, anda membantu ${who}${shelter ? " di " + shelter : ""}.` : `${P[period]} you helped ${who}${shelter ? " at " + shelter : ""}.`);
  return [
    (ms ? "Terima kasih! " : "Thank you! ") + line,
    ms ? "Nama dipaparkan dengan izin sahaja, dan jumlah sumbangan tidak pernah dipaparkan." : "Names are shown only with permission, and amounts are never shown.",
    "",
    ms ? "Ingin membantu haiwan yang masih menunggu?" : "Want to help the pets still waiting?",
    howLines("", how, ms), "",
    "#adoptdontshop #adoptmalaysia " + (ms ? "#terimakasih" : "#thankyou"),
  ].join("\n");
}
