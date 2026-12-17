// Ready-to-paste social captions in English and Bahasa Malaysia. Plain templates, no AI text generation.
// The Malay wording should be checked by a native speaker before wide use. Apache-2.0.

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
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

// how: { qr: bool, payLink, payText, handle, shelter (registered name the donor's bank app will show) }
function howLines(name, how, ms) {
  const L = [];
  if (how.qr) L.push(ms ? "• Imbas kod QR dalam gambar (tangkap layar, kemudian pilih \"imbas dari galeri\" dalam aplikasi bank atau e-dompet anda)"
    : "• Scan the QR code in the picture (screenshot it, then choose \"scan from gallery\" in your bank or e-wallet app)");
  if (how.payLink) L.push(ms ? `• Atau guna pautan ini: ${how.payLink}` : `• Or use this link: ${how.payLink}`);
  if (how.payText) L.push(`• ${how.payText}`);
  if (!L.length) L.push(ms ? `• Hantar mesej kepada kami${how.handle ? " " + how.handle : ""} untuk cara menderma`
    : `• Send us a message${how.handle ? " " + how.handle : ""} to find out how to give`);
  if (name) L.push(ms ? `Sila tulis "${name}" sebagai rujukan bayaran.` : `Please write "${name}" in the payment reference.`);
  if ((how.qr || how.payLink) && how.shelter)  // fake shelter QR codes are a known scam in Malaysia
    L.push(ms ? `Sebelum membayar, pastikan nama penerima pada skrin pembayaran ialah "${how.shelter}". Kami tidak akan meminta anda membayar melalui mesej peribadi.`
              : `Before you pay, check that the name on the payment screen is "${how.shelter}". We will never ask you to pay through a private message.`);
  return L.join("\n");
}

// pet: { name, type, needsHelp, info?, facts }   cost: RM per day (0 = unknown)
export function sponsorCaption({ pet, how, cost, lang = "en" }) {
  const ms = lang === "ms", n = pet.name;
  const f = pet.info ? facts(pet.info, lang) : pet.facts;
  const wait = pet.needsHelp ? (ms ? `Haiwan seperti ${n} selalunya menunggu lebih lama untuk mendapat rumah. ` : `Pets like ${n} often wait longer for a home. `) : "";
  const pay = cost > 0
    ? (ms ? `Sementara ${n} menunggu, sumbangan anda menampung makanan dan penjagaan: RM 10 = ${daysFor(10, cost)} hari.`
          : `While ${n} waits, your gift pays for food and care: RM 10 = ${plural(daysFor(10, cost), "day")}.`)
    : (ms ? `Setiap sumbangan untuk makanan dan penjagaan ${n} sementara menunggu rumah.` : `Every gift pays for ${n}'s food and care while ${n} waits for a home.`);
  const tags = `#adoptdontshop #adoptmalaysia ${TAGS[pet.type]?.[lang] || ""} ${ms ? "#tajahaiwan" : "#sponsorapet"}`.replace(/\s+/g, " ").trim();
  return [
    ms ? `Kenali ${n} 🐾` : `Meet ${n} 🐾`, f, "",
    wait + pay, "",
    ms ? `Cara menaja ${n}:` : `How to sponsor ${n}:`, howLines(n, how, ms), "",
    ms ? `Berminat untuk adopt ${n}? Hantar mesej kepada kami${how.handle ? " " + how.handle : ""}.`
       : `Want to adopt ${n}? Send us a message${how.handle ? " " + how.handle : ""}.`,
    "", tags,
  ].join("\n");
}

// One caption for several pets (the group card). pets: [{ name, type, info?, facts, needsHelp }]
export function groupCaption({ pets, how, cost, lang = "en" }) {
  const ms = lang === "ms";
  const lines = pets.map((p) => `• ${p.name}: ${p.info ? facts(p.info, lang) : p.facts}`);
  const pay = cost > 0
    ? (ms ? `Sumbangan anda menampung makanan dan penjagaan sementara mereka menunggu: RM 10 = ${daysFor(10, cost)} hari untuk seekor haiwan.`
          : `Your gift pays for food and care while they wait: RM 10 = ${plural(daysFor(10, cost), "day")} for one pet.`)
    : (ms ? "Setiap sumbangan untuk makanan dan penjagaan mereka sementara menunggu rumah." : "Every gift pays for their food and care while they wait for a home.");
  const types = new Set(pets.map((p) => p.type));
  const tags = `#adoptdontshop #adoptmalaysia ${[...types].map((t) => TAGS[t]?.[lang] || "").join(" ")} ${ms ? "#tajahaiwan" : "#sponsorapet"}`.replace(/\s+/g, " ").trim();
  return [
    ms ? `Mereka masih menunggu rumah 🐾` : `Still waiting for a home 🐾`, ...lines, "",
    pay, "",
    ms ? "Cara menaja:" : "How to sponsor:", howLines("", how, ms),
    ...(how.qr || how.payLink || how.payText ? [ms ? "Tulis nama haiwan yang anda pilih sebagai rujukan bayaran." : "Write the name of the pet you chose in the payment reference."] : []), "",
    ms ? `Berminat untuk adopt? Hantar mesej kepada kami${how.handle ? " " + how.handle : ""}.` : `Want to adopt one of them? Send us a message${how.handle ? " " + how.handle : ""}.`,
    "", tags,
  ].join("\n");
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
    (ms ? "Terima kasih! 💛 " : "Thank you! 💛 ") + line,
    ms ? "Nama dipaparkan dengan izin sahaja, dan jumlah sumbangan tidak pernah dipaparkan." : "Names are shown only with permission, and amounts are never shown.",
    "",
    ms ? "Ingin membantu haiwan yang masih menunggu?" : "Want to help the pets still waiting?",
    howLines("", how, ms), "",
    "#adoptdontshop #adoptmalaysia " + (ms ? "#terimakasih" : "#thankyou"),
  ].join("\n");
}
