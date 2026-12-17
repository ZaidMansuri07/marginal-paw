// Shareable images made in the browser (canvas): sponsor cards (9:16 story and 4:5 feed), update posts, the group
// picture and the thank-you post, in English or Bahasa Malaysia, with the shelter's own payment QR if it added one.
// Thank-you post rules: opt-in names only, groups by how often people gave, NEVER amounts or money ranks. Apache-2.0.
const INK = "#22211f", PAPER = "#f4efe6", ACCENT = "#b4441f", MUTED = "#6b6458", GOOD = "#2f6b45", LINE = "#d9d0c1", BLANK = "#e6ddcd";
const SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif", SERIF = "Georgia, 'Times New Roman', serif";
const RM = (v) => "RM " + (Math.round(v * 100) / 100).toLocaleString("en-MY", { maximumFractionDigits: 2 });

const T = {
  en: {
    sponsor: (n) => `Sponsor ${n}`, every: "Every gift goes to food, vet care and shelter.", scan: "Scan to give", ref: (r) => `Reference: ${r}`, qrHere: "Your DuitNow QR goes here",
    days: (rm, d) => `RM ${rm} = ${d} day${d === 1 ? "" : "s"} of food & care`,
    inCare: (d) => (d === 0 ? "New in our care today" : `${d} day${d === 1 ? "" : "s"} in our care`),
    pays: "Your gift pays for", of: (a, b, when) => `${RM(a)} of ${RM(b)} received${when ? `, as of ${when}` : ""}`, total: (b) => `${RM(b)} in total`,
    more: (k) => `+ ${k} more on the list`, direct: (s) => (s ? `You pay ${s} directly. No platform takes a cut.` : "You pay us directly. No platform takes a cut."),
    thanks: "Thank you!", our: "Our shelter", demo: "DEMO - simulated", update: "Update", receipt: "Receipt",
    period: { week: "this week", month: "this month", all: "so far" },
    funded: (d, p) => `Together you funded ${d} day${d === 1 ? "" : "s"} of food & care for ${p ? `${p} pet${p === 1 ? "" : "s"}` : "the pets in our care"}.`,
    helped: (p) => `Together you helped ${p ? `${p} pet${p === 1 ? "" : "s"}` : "the pets in our care"}.`,
    groups: [["Guardian Angels", "gave in 3 or more months"], ["Kibble Club", "gave more than once"], ["New Friends", "first gift"]],
    quiet: (n) => `+ ${n} kind friend${n === 1 ? "" : "s"} who gave quietly`,
    rule: "Names shown only with permission. Amounts are never shown.",
  },
  ms: {
    sponsor: (n) => `Taja ${n}`, every: "Setiap sumbangan untuk makanan, rawatan dan tempat tinggal.", scan: "Imbas untuk menderma", ref: (r) => `Rujukan: ${r}`, qrHere: "DuitNow QR anda di sini",
    days: (rm, d) => `RM ${rm} = ${d} hari makanan & penjagaan`,
    inCare: (d) => (d === 0 ? "Baru tiba hari ini" : `${d} hari dalam jagaan kami`),
    pays: "Sumbangan anda untuk", of: (a, b, when) => `${RM(a)} daripada ${RM(b)} diterima${when ? `, setakat ${when}` : ""}`, total: (b) => `Jumlah: ${RM(b)}`,
    more: (k) => `+ ${k} lagi dalam senarai`, direct: (s) => (s ? `Anda membayar terus kepada ${s}. Tiada potongan platform.` : "Anda membayar terus kepada kami. Tiada potongan platform."),
    thanks: "Terima kasih!", our: "Pusat perlindungan kami", demo: "DEMO - simulasi", update: "Berita terkini", receipt: "Resit",
    period: { week: "minggu ini", month: "bulan ini", all: "setakat ini" },
    funded: (d, p) => `Bersama, anda menampung ${d} hari makanan & penjagaan untuk ${p ? `${p} ekor haiwan` : "haiwan dalam jagaan kami"}.`,
    helped: (p) => `Bersama, anda membantu ${p ? `${p} ekor haiwan` : "haiwan dalam jagaan kami"}.`,
    groups: [["Malaikat Penjaga", "menderma dalam 3 bulan atau lebih"], ["Kelab Kibble", "menderma lebih sekali"], ["Kawan Baharu", "sumbangan pertama"]],
    quiet: (n) => `+ ${n} kawan baik yang menderma secara senyap`,
    rule: "Nama dipaparkan dengan izin sahaja. Jumlah tidak pernah dipaparkan.",
  },
};

function wrap(g, text, x, y, maxW, lineH, maxLines = 99) {
  const words = String(text).split(/\s+/); let line = "", n = 0;
  for (const w of words) {
    const t = line ? line + " " + w : w;
    if (g.measureText(t).width > maxW && line) {
      g.fillText(line, x, y); y += lineH; line = w;
      if (++n >= maxLines - 1) { line = words.slice(words.indexOf(w)).join(" "); break; }
    } else line = t;
  }
  if (line) {
    if (g.measureText(line).width > maxW) { while (g.measureText(line + "…").width > maxW && line.length > 1) line = line.slice(0, -1); line += "…"; }
    g.fillText(line, x, y); y += lineH;
  }
  return y;
}
// one line of text: shrink the font until it fits, then cut with "…"
function fitLine(g, text, x, y, maxW, weight, size, min, face = SANS) {
  let s = size; g.font = `${weight} ${s}px ${face}`;
  while (s > min && g.measureText(text).width > maxW) { s -= 2; g.font = `${weight} ${s}px ${face}`; }
  let t = String(text);
  if (g.measureText(t).width > maxW) { while (t.length > 1 && g.measureText(t + "…").width > maxW) t = t.slice(0, -1); t += "…"; }
  g.fillText(t, x, y);
}
const loadImg = (src) => new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = src; });
const tryImg = (src) => (src ? loadImg(src).catch(() => null) : Promise.resolve(null));

function cover(g, img, x, y, w, h) {  // draw like CSS object-fit: cover
  const s = Math.max(w / img.width, h / img.height), sw = w / s, sh = h / s;
  g.drawImage(img, (img.width - sw) / 2, (img.height - sh) / 2, sw, sh, x, y, w, h);
}
function contain(g, img, x, y, w, h) {  // receipts: show the whole paper
  const s = Math.min(w / img.width, h / img.height), dw = img.width * s, dh = img.height * s;
  g.drawImage(img, x + (w - dw) / 2, y + (h - dh) / 2, dw, dh);
}
// no photo: a plain panel with the first letter of the name
function blankPhoto(g, x, y, w, h, name) {
  g.fillStyle = BLANK; g.fillRect(x, y, w, h);
  g.fillStyle = "#cdbfa8"; g.textAlign = "center"; g.font = `700 ${Math.round(Math.min(w, h) * 0.5)}px ${SERIF}`;
  g.fillText((String(name || "?").trim()[0] || "?").toUpperCase(), x + w / 2, y + h / 2 + Math.min(w, h) * 0.18); g.textAlign = "left";
}
function demoStamp(g, W, label) {
  g.save(); g.fillStyle = "rgba(34,33,31,.88)"; g.fillRect(W - 330, 30, 300, 56);
  g.fillStyle = "#fff"; g.font = `700 28px ${SANS}`; g.textAlign = "center"; g.fillText(label, W - 180, 68); g.restore();
}
function drawQR(g, img, x, y, s, label) {  // white box so the code scans on any background
  const pad = 18;
  g.save(); g.fillStyle = "#fff"; g.strokeStyle = LINE; g.lineWidth = 2;
  roundRect(g, x - pad, y - pad, s + 2 * pad, s + 2 * pad + 52, 10); g.fill(); g.stroke(); g.restore();
  const r = Math.min(s / img.width, s / img.height), w = img.width * r, h = img.height * r;
  g.drawImage(img, x + (s - w) / 2, y + (s - h) / 2, w, h);
  g.fillStyle = INK; g.textAlign = "center"; fitLine(g, label, x + s / 2, y + s + 40, s + 2 * pad - 16, 700, 28, 18); g.textAlign = "left";
}
function qrSpot(g, x, y, s, text, label) {  // demo only: shows where the shelter's own QR will go
  const pad = 18;
  g.save(); g.setLineDash([12, 9]); g.strokeStyle = MUTED; g.lineWidth = 3;
  roundRect(g, x - pad, y - pad, s + 2 * pad, s + 2 * pad + 52, 10); g.stroke(); g.restore();
  g.fillStyle = MUTED; g.textAlign = "center"; g.font = `600 ${Math.round(s / 9)}px ${SANS}`;
  wrap(g, text, x + s / 2, y + s / 2 - s / 12, s - 24, Math.round(s / 7), 3);
  g.fillStyle = INK; fitLine(g, label, x + s / 2, y + s + 40, s + 2 * pad - 16, 700, 28, 18); g.textAlign = "left";
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}
function tag(g, text, x, y, size) {  // dark label on the photo: "47 days in our care"
  g.font = `700 ${size}px ${SANS}`;
  const w = g.measureText(text).width + size * 1.1, h = size * 1.9;
  g.fillStyle = INK; roundRect(g, x, y - h, w, h, 6); g.fill();
  g.fillStyle = "#fff"; g.fillText(text, x + size * 0.55, y - h * 0.32);
}
function tick(g, x, y, s, on) {  // box, ticked when the item is covered or done
  g.save(); g.lineWidth = 3;
  if (on) { g.fillStyle = GOOD; roundRect(g, x, y, s, s, 5); g.fill(); g.strokeStyle = "#fff"; g.lineWidth = s / 7;
    g.beginPath(); g.moveTo(x + s * 0.24, y + s * 0.52); g.lineTo(x + s * 0.43, y + s * 0.72); g.lineTo(x + s * 0.78, y + s * 0.3); g.stroke(); }
  else { g.strokeStyle = MUTED; roundRect(g, x + 1.5, y + 1.5, s - 3, s - 3, 5); g.stroke(); }
  g.restore();
}
function bar(g, x, y, w, h, frac) {
  g.fillStyle = LINE; roundRect(g, x, y, w, h, h / 2); g.fill();
  if (frac > 0) { g.fillStyle = ACCENT; roundRect(g, x, y, Math.max(h, w * Math.min(1, frac)), h, h / 2); g.fill(); }
}

// groups: { guardians: [names], club: [names], friends: [names], anonymous: n }   period: "week" | "month" | "all"
export async function thankYouPost({ shelter, handle, period, groups, careDays, pets, simulated, qrSrc, lang = "en" }) {
  const L = T[lang] || T.en;
  const W = 1080, H = 1350, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = PAPER; g.fillRect(0, 0, W, H);
  g.fillStyle = INK; g.textAlign = "left";
  fitLine(g, L.thanks, 80, 190, W - 160, 700, 96, 60, SERIF);
  g.fillStyle = MUTED; fitLine(g, `${shelter || L.our} - ${L.period[period] || ""}`, 80, 250, W - 160, 500, 38, 26);
  let y = 340;
  const qrImg = await tryImg(qrSrc);
  const QS = 220, qx = W - 80 - QS, qy = H - 60 - 52 - QS, colW = qrImg ? qx - 18 - 40 - 80 : W - 160;
  g.fillStyle = INK; g.font = `600 40px ${SANS}`;
  y = wrap(g, careDays != null ? L.funded(Math.floor(careDays), pets) : L.helped(pets), 80, y, W - 160, 52, 3) + 30;
  const lists = [groups.guardians, groups.club, groups.friends];
  L.groups.forEach(([title, sub], i) => {
    const names = lists[i];
    if (!names.length || y > H - 260) return;
    g.fillStyle = ACCENT; g.font = `700 44px ${SERIF}`; g.fillText(title, 80, y);
    const tw = g.measureText(title).width;
    g.fillStyle = MUTED; g.font = `400 28px ${SANS}`; g.fillText(sub, 80 + tw + 18, y);
    y += 58; g.fillStyle = INK; g.font = `500 36px ${SANS}`;
    y = wrap(g, names.join("  ·  "), 80, y, y > qy - 80 ? colW : W - 160, 48, 4) + 26;
  });
  if (groups.anonymous) { g.fillStyle = INK; fitLine(g, L.quiet(groups.anonymous), 80, Math.min(y + 10, H - 210), colW, 500, 34, 24); }
  if (handle) { g.fillStyle = ACCENT; fitLine(g, handle, 80, H - 150, colW, 700, 32, 22); }
  g.fillStyle = MUTED; g.font = `400 26px ${SANS}`;
  wrap(g, L.rule, 80, H - 105, colW, 32, 2);
  if (qrImg) drawQR(g, qrImg, qx, qy, QS, L.scan);
  if (simulated) demoStamp(g, W, L.demo);
  return c;
}

// Story: Instagram/WhatsApp cover the top ~250 px (name bar) and bottom ~250 px (reply bar), so all text and
// the QR stay between y = 250 and y = 1670; the photo may run under the top bar.
const LAYOUT = {
  story: { W: 1080, H: 1920, photoH: 1000, tagSize: 38, nameY: 1112, nameSize: 100, factsY: 1172, factsSize: 38,
    listY: 1262, label: 36, item: 36, rowH: 54, maxRows: 4, qr: 260, qrY: 1250, footY: 1652, foot: 30 },
  feed: { W: 1080, H: 1350, photoH: 620, tagSize: 32, nameY: 724, nameSize: 84, factsY: 776, factsSize: 32,
    listY: 852, label: 32, item: 31, rowH: 47, maxRows: 4, qr: 230, qrY: 852, footY: 1298, foot: 26 },
};

// pet: { name, factsText }  coverSrc / qrSrc: data URLs or null.  days: days in care (or null).
// list: { rows: [{ what, rm, covered, done }], goal, raised, asOf } or null (then the card shows days of care).
export async function sponsorCard({ pet, coverSrc, qrSrc, shelter = {}, costPerDay, simulated, format = "story", lang = "en", days = null, list = null, ref = "", qrPlaceholder = false }) {
  const L = T[lang] || T.en, K = LAYOUT[format] || LAYOUT.story;
  const { W, H } = K, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = PAPER; g.fillRect(0, 0, W, H);
  const [photo, qrImg] = await Promise.all([tryImg(coverSrc), tryImg(qrSrc)]);
  const name = pet.name || "This friend";
  if (photo) cover(g, photo, 0, 0, W, K.photoH); else blankPhoto(g, 0, 0, W, K.photoH, name);
  if (days != null) tag(g, L.inCare(days), 60, K.photoH - 40, K.tagSize);

  g.textAlign = "left"; g.fillStyle = INK;
  fitLine(g, name, 80, K.nameY, W - 160, 700, K.nameSize, 56, SERIF);
  g.fillStyle = MUTED; fitLine(g, pet.factsText || "", 80, K.factsY, W - 160, 500, K.factsSize, 24);

  const spot = !qrImg && qrPlaceholder, qx = W - 80 - K.qr, textW = qrImg || spot ? qx - 40 - 80 - 18 : W - 160;
  let y = K.listY;
  if (list && list.rows.length) {
    g.fillStyle = ACCENT; fitLine(g, L.pays, 80, y, textW, 700, K.label, 24); y += K.rowH + 6;
    const shown = list.rows.slice(0, list.rows.length > K.maxRows ? K.maxRows - 1 : K.maxRows), box = Math.round(K.item * 0.95);
    for (const r of shown) {
      tick(g, 80, y - box + 4, box, r.covered || r.done);
      g.font = `700 ${K.item}px ${SANS}`; const price = RM(r.rm), pw = g.measureText(price).width;
      g.fillStyle = INK; g.textAlign = "right"; g.fillText(price, 80 + textW, y); g.textAlign = "left";
      g.fillStyle = r.covered || r.done ? MUTED : INK; fitLine(g, r.what, 80 + box + 18, y, textW - box - 18 - pw - 20, 500, K.item, 20);
      y += K.rowH;
    }
    if (shown.length < list.rows.length) { g.fillStyle = MUTED; fitLine(g, L.more(list.rows.length - shown.length), 80, y, textW, 500, K.item - 4, 20); y += K.rowH; }
    y += 2;
    bar(g, 80, y - K.item * 0.6, textW, Math.round(K.item * 0.42), list.goal ? list.raised / list.goal : 0);
    y += K.item * 0.9;
    g.fillStyle = MUTED; fitLine(g, list.raised ? L.of(list.raised, list.goal, list.asOf) : L.total(list.goal), 80, y, textW, 500, K.item - 6, 18);
  } else {
    g.fillStyle = ACCENT; fitLine(g, L.sponsor(name), 80, y + 10, textW, 700, K.label + 16, 30, SERIF); y += K.rowH + 24;
    g.fillStyle = INK; g.font = `500 ${K.item}px ${SANS}`;
    const items = costPerDay > 0 ? [10, 30].map((rm) => L.days(rm, Math.floor(10 * rm / costPerDay) / 10)) : [L.every];
    for (const t of items) y = wrap(g, t, 80, y, textW, K.rowH, 2) + 6;
  }

  if (qrImg) drawQR(g, qrImg, qx, K.qrY, K.qr, ref ? L.ref(ref) : L.scan);
  else if (spot) qrSpot(g, qx, K.qrY, K.qr, L.qrHere, ref ? L.ref(ref) : L.scan);
  g.fillStyle = MUTED;
  const foot = [shelter.handle, qrImg || spot || shelter.name ? L.direct(shelter.name) : ""].filter(Boolean).join("  ·  ");
  if (foot) fitLine(g, foot, 80, K.footY, W - 160, 500, K.foot, 18);
  if (simulated) demoStamp(g, W, L.demo);
  return c;
}

// An update post (feed 4:5): big headline, the pet photo (and the receipt photo when an item is done),
// progress if there is a list.
export async function updateCard({ headline, sub = "", pet = {}, coverSrc, receiptSrc, list = null, shelter = {}, simulated, lang = "en" }) {
  const L = T[lang] || T.en, W = 1080, H = 1350, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = PAPER; g.fillRect(0, 0, W, H);
  const [photo, receipt] = await Promise.all([tryImg(coverSrc), tryImg(receiptSrc)]);
  g.fillStyle = ACCENT; fitLine(g, `${L.update.toUpperCase()}  ·  ${pet.name || ""}`, 80, 112, simulated ? W - 160 - 330 : W - 160, 700, 30, 20);
  g.fillStyle = INK; g.font = `700 68px ${SERIF}`;
  const y0 = wrap(g, headline, 80, 196, W - 160, 80, 3) + 6;
  const bottom = list && list.goal ? 1060 : 1160, top = y0, h = bottom - top;  // leaves room for 2 lines of "still needed" above the footer
  if (receipt) {
    const w = (W - 160 - 24) / 2;
    g.save(); roundRect(g, 80, top, w, h, 10); g.clip();
    if (photo) cover(g, photo, 80, top, w, h); else blankPhoto(g, 80, top, w, h, pet.name); g.restore();
    g.fillStyle = "#fff"; roundRect(g, 80 + w + 24, top, w, h, 10); g.fill();
    contain(g, receipt, 80 + w + 24 + 12, top + 12, w - 24, h - 24);
    tag(g, L.receipt, 80 + w + 24 + 16, top + 62, 26);
  } else {
    g.save(); roundRect(g, 80, top, W - 160, h, 10); g.clip();
    if (photo) cover(g, photo, 80, top, W - 160, h); else blankPhoto(g, 80, top, W - 160, h, pet.name); g.restore();
  }
  let y = bottom + 50;
  if (list && list.goal) {
    bar(g, 80, y - 18, W - 160, 16, list.raised / list.goal);
    g.fillStyle = MUTED; fitLine(g, L.of(list.raised, list.goal, list.asOf), 80, y + 30, W - 160, 500, 28, 18); y += 70;
  }
  if (sub) { g.fillStyle = INK; g.font = `500 30px ${SANS}`; wrap(g, sub, 80, y + 6, W - 160, 38, 2); }
  const foot = [shelter.name, shelter.handle].filter(Boolean).join("  ·  ");
  if (foot) { g.fillStyle = MUTED; fitLine(g, foot, 80, 1310, W - 160, 500, 26, 18); }
  if (simulated) demoStamp(g, W, L.demo);
  return c;
}

// Several pets on one picture (2-6), for shelters that post a weekly "who is waiting" round-up.
// pets: [{ name, factsText, coverSrc, days }]. Same safe zones as the single card.
const GT = {
  en: { title: "Still waiting for a home", cta: "Sponsor one of them", every: "Every gift goes to food, vet care and shelter.",
    day: (rm, d) => `RM ${rm} = ${d} day${d === 1 ? "" : "s"} of food & care for one pet`, days: (d) => `${d} day${d === 1 ? "" : "s"} in care` },
  ms: { title: "Masih menunggu rumah", cta: "Taja salah seekor", every: "Setiap sumbangan untuk makanan, rawatan dan tempat tinggal.",
    day: (rm, d) => `RM ${rm} = ${d} hari makanan & penjagaan untuk seekor haiwan`, days: (d) => `${d} hari dalam jagaan` },
};
const GLAYOUT = {
  story: { W: 1080, H: 1920, titleY: 340, gridY: 390, gridB: 1290, ctaY: 1400, itemY: 1462, qr: 250, qrY: 1340, footY: 1650 },
  feed: { W: 1080, H: 1350, titleY: 118, gridY: 160, gridB: 1000, ctaY: 1090, itemY: 1146, qr: 210, qrY: 1050, footY: 1300 },
};
export async function groupCard({ pets, qrSrc, shelter = {}, costPerDay, simulated, format = "feed", lang = "en", qrPlaceholder = false }) {
  const L = GT[lang] || GT.en, K = GLAYOUT[format] || GLAYOUT.feed, list = pets.slice(0, 6), n = list.length;
  const { W, H } = K, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = PAPER; g.fillRect(0, 0, W, H);
  const titleW = simulated && K.titleY < 200 ? W - 80 - 80 - 300 - 30 : W - 160;  // keep clear of the DEMO stamp (top right)
  g.fillStyle = INK; g.textAlign = "left"; fitLine(g, L.title, 80, K.titleY, titleW, 700, 72, 44, SERIF);
  const cols = n >= 5 ? 3 : 2, rows = Math.ceil(n / cols), gap = 24, labelH = cols === 3 ? 96 : 108;
  const tileW = (W - 160 - gap * (cols - 1)) / cols;
  const photoH = Math.min(tileW, (K.gridB - K.gridY - rows * labelH - gap * (rows - 1)) / rows);
  const imgs = await Promise.all(list.map((p) => tryImg(p.coverSrc)));
  list.forEach((p, i) => {
    const r = Math.floor(i / cols), inRow = Math.min(cols, n - r * cols), col = i % cols;
    const rowW = inRow * tileW + (inRow - 1) * gap, x0 = (W - rowW) / 2 + col * (tileW + gap), y0 = K.gridY + r * (photoH + labelH + gap);
    g.save(); roundRect(g, x0, y0, tileW, photoH, 10); g.clip();
    if (imgs[i]) cover(g, imgs[i], x0, y0, tileW, photoH); else blankPhoto(g, x0, y0, tileW, photoH, p.name);
    g.restore();
    if (p.days != null) tag(g, L.days(p.days), x0 + 12, y0 + photoH - 12, cols === 3 ? 22 : 26);
    g.fillStyle = INK; fitLine(g, p.name || "Friend", x0 + 4, y0 + photoH + 48, tileW - 8, 700, cols === 3 ? 40 : 48, 26, SERIF);
    g.fillStyle = MUTED; fitLine(g, p.factsText || "", x0 + 4, y0 + photoH + 90, tileW - 8, 500, cols === 3 ? 25 : 30, 20);
  });
  const qrImg = await tryImg(qrSrc);
  const spot = !qrImg && qrPlaceholder, qx = W - 80 - K.qr, textW = qrImg || spot ? qx - 18 - 40 - 80 : W - 160;
  g.fillStyle = ACCENT; fitLine(g, L.cta, 80, K.ctaY, textW, 700, 54, 34, SERIF);
  g.fillStyle = INK; g.font = `500 34px ${SANS}`;
  wrap(g, costPerDay > 0 ? L.day(10, Math.floor(100 / costPerDay) / 10) : L.every, 80, K.itemY, textW, 44, 3);
  if (qrImg) drawQR(g, qrImg, qx, K.qrY, K.qr, (T[lang] || T.en).scan);
  else if (spot) qrSpot(g, qx, K.qrY, K.qr, (T[lang] || T.en).qrHere, (T[lang] || T.en).scan);
  const foot = [shelter.name, shelter.handle].filter(Boolean).join("  ·  ");
  if (foot) { g.fillStyle = MUTED; fitLine(g, foot, 80, K.footY, qrImg || spot ? qx - 18 - 30 - 80 : W - 160, 500, 32, 22); }
  if (simulated) demoStamp(g, W, (T[lang] || T.en).demo);
  return c;
}

export const canvasToBlob = (c, type = "image/png", q) => new Promise((r) => c.toBlob(r, type, q));
export const canvasToBlobURL = (c) => new Promise((r) => c.toBlob((b) => r(URL.createObjectURL(b)), "image/png"));
