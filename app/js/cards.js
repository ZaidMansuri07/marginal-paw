// Shareable images made in the browser (canvas): the shelter's thank-you post and sponsor cards
// (9:16 story and 4:5 feed), in English or Bahasa Malaysia, with the shelter's own payment QR if it added one.
// Thank-you post rules: opt-in names only, groups by how often people gave, NEVER amounts or money ranks. Apache-2.0.
const INK = "#1d2b36", ACCENT = "#e4572e", SOFT = "#fff6ec", MUTED = "#5b6770";
const FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";

const T = {
  en: {
    sponsor: (n) => `Sponsor ${n}`, every: "Every gift goes to food, vet care and shelter.", scan: "Scan to give",
    days: (rm, d) => `RM ${rm} = ${d} day${d === 1 ? "" : "s"} of food & care`,
    thanks: "Thank you!", our: "Our shelter", demo: "DEMO - simulated",
    period: { week: "this week", month: "this month", all: "so far" },
    funded: (d, p) => `Together you funded ${d} day${d === 1 ? "" : "s"} of food & care for ${p ? `${p} pet${p === 1 ? "" : "s"}` : "the pets in our care"}.`,
    helped: (p) => `Together you helped ${p ? `${p} pet${p === 1 ? "" : "s"}` : "the pets in our care"}.`,
    groups: [["Guardian Angels", "gave in 3 or more months"], ["Kibble Club", "gave more than once"], ["New Friends", "first gift"]],
    quiet: (n) => `+ ${n} kind friend${n === 1 ? "" : "s"} who gave quietly`,
    rule: "Names shown only with permission. Amounts are never shown.",
  },
  ms: {
    sponsor: (n) => `Taja ${n}`, every: "Setiap sumbangan untuk makanan, rawatan dan tempat tinggal.", scan: "Imbas untuk menderma",
    days: (rm, d) => `RM ${rm} = ${d} hari makanan & penjagaan`,
    thanks: "Terima kasih!", our: "Pusat perlindungan kami", demo: "DEMO - simulasi",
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
function fitLine(g, text, x, y, maxW, weight, size, min) {
  let s = size; g.font = `${weight} ${s}px ${FONT}`;
  while (s > min && g.measureText(text).width > maxW) { s -= 4; g.font = `${weight} ${s}px ${FONT}`; }
  let t = String(text);
  if (g.measureText(t).width > maxW) { while (t.length > 1 && g.measureText(t + "…").width > maxW) t = t.slice(0, -1); t += "…"; }
  g.fillText(t, x, y);
}
const loadImg = (src) => new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = src; });

function cover(g, img, x, y, w, h) {  // draw like CSS object-fit: cover
  const s = Math.max(w / img.width, h / img.height), sw = w / s, sh = h / s;
  g.drawImage(img, (img.width - sw) / 2, (img.height - sh) / 2, sw, sh, x, y, w, h);
}
function demoStamp(g, W, label) {
  g.save(); g.fillStyle = "rgba(29,43,54,.85)"; g.fillRect(W - 330, 30, 300, 56);
  g.fillStyle = "#fff"; g.font = `700 28px ${FONT}`; g.textAlign = "center"; g.fillText(label, W - 180, 68); g.restore();
}
function drawQR(g, img, x, y, s, label) {  // white box so the code scans on any background
  const pad = 18;
  g.save(); g.shadowColor = "rgba(0,0,0,.15)"; g.shadowBlur = 16; g.fillStyle = "#fff";
  roundRect(g, x - pad, y - pad, s + 2 * pad, s + 2 * pad + 52, 18); g.fill(); g.restore();
  const r = Math.min(s / img.width, s / img.height), w = img.width * r, h = img.height * r;
  g.drawImage(img, x + (s - w) / 2, y + (s - h) / 2, w, h);
  g.fillStyle = INK; g.textAlign = "center"; fitLine(g, label, x + s / 2, y + s + 40, s + 2 * pad - 16, 700, 28, 18); g.textAlign = "left";
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

// groups: { guardians: [names], club: [names], friends: [names], anonymous: n }   period: "week" | "month" | "all"
export async function thankYouPost({ shelter, handle, period, groups, careDays, pets, simulated, qrSrc, lang = "en" }) {
  const L = T[lang] || T.en;
  const W = 1080, H = 1350, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = SOFT; g.fillRect(0, 0, W, H);
  g.fillStyle = ACCENT; g.fillRect(0, 0, W, 18);
  g.fillStyle = INK; g.textAlign = "left";
  fitLine(g, L.thanks, 80, 190, W - 160, 800, 92, 60);
  g.fillStyle = MUTED; fitLine(g, `${shelter || L.our} - ${L.period[period] || ""}`, 80, 250, W - 160, 500, 38, 26);
  let y = 340;
  let qrImg = null;
  if (qrSrc) { try { qrImg = await loadImg(qrSrc); } catch { /* skip */ } }
  const QS = 220, qx = W - 80 - QS, qy = H - 60 - 52 - QS, colW = qrImg ? qx - 18 - 40 - 80 : W - 160;
  g.fillStyle = INK; g.font = `600 40px ${FONT}`;
  y = wrap(g, careDays != null ? L.funded(Math.floor(careDays), pets) : L.helped(pets), 80, y, W - 160, 52, 3) + 30;
  const lists = [groups.guardians, groups.club, groups.friends];
  L.groups.forEach(([title, sub], i) => {
    const names = lists[i];
    if (!names.length || y > H - 260) return;
    g.fillStyle = ACCENT; g.font = `800 44px ${FONT}`; g.fillText(title, 80, y);
    const tw = g.measureText(title).width;
    g.fillStyle = MUTED; g.font = `400 28px ${FONT}`; g.fillText(sub, 80 + tw + 18, y);
    y += 58; g.fillStyle = INK; g.font = `500 36px ${FONT}`;
    y = wrap(g, names.join("  ·  "), 80, y, y > qy - 80 ? colW : W - 160, 48, 4) + 26;
  });
  if (groups.anonymous) { g.fillStyle = INK; fitLine(g, L.quiet(groups.anonymous), 80, Math.min(y + 10, H - 210), colW, 500, 34, 24); }
  if (handle) { g.fillStyle = ACCENT; fitLine(g, handle, 80, H - 150, colW, 700, 32, 22); }
  g.fillStyle = MUTED; g.font = `400 26px ${FONT}`;
  wrap(g, L.rule, 80, H - 105, colW, 32, 2);
  if (qrImg) drawQR(g, qrImg, qx, qy, QS, L.scan);
  if (simulated) demoStamp(g, W, L.demo);
  return c;
}

// Story: Instagram/WhatsApp cover the top ~250 px (name bar) and bottom ~250 px (reply bar), so all text and
// the QR stay between y = 250 and y = 1670; the photo may run under the top bar.
const LAYOUT = {
  story: { W: 1080, H: 1920, photoH: 1000, fade: 260, nameY: 1110, nameSize: 104, factsY: 1180, factsSize: 42, factsLH: 54,
    ctaY: 1360, ctaSize: 58, itemsY: 1440, itemSize: 38, itemLH: 50, qr: 280, qrY: 1310, footY: 1660, band: true },
  feed: { W: 1080, H: 1350, photoH: 720, fade: 200, nameY: 812, nameSize: 88, factsY: 868, factsSize: 36, factsLH: 46,
    ctaY: 1000, ctaSize: 52, itemsY: 1066, itemSize: 34, itemLH: 44, qr: 250, qrY: 960, footY: 1280 },
};

// pet: { name, factsText }  coverSrc / qrSrc: data URLs or null
export async function sponsorCard({ pet, coverSrc, qrSrc, shelter = {}, costPerDay, simulated, format = "story", lang = "en" }) {
  const L = T[lang] || T.en, K = LAYOUT[format] || LAYOUT.story;
  const { W, H } = K, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = SOFT; g.fillRect(0, 0, W, H);
  if (coverSrc) { try { cover(g, await loadImg(coverSrc), 0, 0, W, K.photoH); } catch { /* no photo */ } }
  const grad = g.createLinearGradient(0, K.photoH - K.fade, 0, K.photoH);
  grad.addColorStop(0, "rgba(255,246,236,0)"); grad.addColorStop(1, SOFT);
  g.fillStyle = grad; g.fillRect(0, K.photoH - K.fade, W, K.fade);
  const name = pet.name || "This friend";
  g.textAlign = "left"; g.fillStyle = INK;
  fitLine(g, name, 80, K.nameY, W - 160, 800, K.nameSize, 56);
  g.font = `500 ${K.factsSize}px ${FONT}`; g.fillStyle = MUTED;
  wrap(g, pet.factsText || "", 80, K.factsY, W - 160, K.factsLH, 2);

  let qrImg = null;
  if (qrSrc) { try { qrImg = await loadImg(qrSrc); } catch { /* skip */ } }
  const qx = W - 80 - K.qr, textW = qrImg ? qx - 18 - 40 - 80 : W - 160;
  g.fillStyle = ACCENT; fitLine(g, L.sponsor(name), 80, K.ctaY, textW, 800, K.ctaSize, 36);
  g.fillStyle = INK; g.font = `500 ${K.itemSize}px ${FONT}`;
  const items = costPerDay > 0 ? [10, 30].map((rm) => L.days(rm, Math.floor(10 * rm / costPerDay) / 10)) : [L.every];
  let y = K.itemsY;
  for (const t of items) y = wrap(g, t, 80, y, textW, K.itemLH, 2) + 8;

  if (qrImg) drawQR(g, qrImg, qx, K.qrY, K.qr, L.scan);
  const foot = [shelter.name, shelter.handle].filter(Boolean).join("  ·  ");
  if (foot) { g.fillStyle = MUTED; fitLine(g, foot, 80, K.footY, qrImg ? qx - 18 - 30 - 80 : W - 160, 500, 32, 22); }
  if (K.band) { g.fillStyle = ACCENT; g.fillRect(0, H - 18, W, 18); }  // bottom strip: decoration only (reply bar covers it)
  if (simulated) demoStamp(g, W, L.demo);
  return c;
}

// Several pets on one picture (2-6), for shelters that post a weekly "who is waiting" round-up.
// pets: [{ name, factsText, coverSrc }]. Same safe zones as the single card.
const GT = {
  en: { title: "Waiting for a home", cta: "Sponsor one of them", every: "Every gift goes to food, vet care and shelter.",
    day: (rm, d) => `RM ${rm} = ${d} day${d === 1 ? "" : "s"} of food & care for one pet` },
  ms: { title: "Menunggu rumah", cta: "Taja salah seekor", every: "Setiap sumbangan untuk makanan, rawatan dan tempat tinggal.",
    day: (rm, d) => `RM ${rm} = ${d} hari makanan & penjagaan untuk seekor haiwan` },
};
const GLAYOUT = {
  story: { W: 1080, H: 1920, titleY: 340, gridY: 390, gridB: 1290, ctaY: 1400, itemY: 1462, qr: 250, qrY: 1340, footY: 1650, band: true },
  feed: { W: 1080, H: 1350, titleY: 118, gridY: 160, gridB: 1000, ctaY: 1090, itemY: 1146, qr: 210, qrY: 1050, footY: 1300 },
};
export async function groupCard({ pets, qrSrc, shelter = {}, costPerDay, simulated, format = "feed", lang = "en" }) {
  const L = GT[lang] || GT.en, K = GLAYOUT[format] || GLAYOUT.feed, list = pets.slice(0, 6), n = list.length;
  const { W, H } = K, c = document.createElement("canvas"); c.width = W; c.height = H;
  const g = c.getContext("2d");
  g.fillStyle = SOFT; g.fillRect(0, 0, W, H);
  g.fillStyle = ACCENT; g.fillRect(0, 0, W, 18);
  const titleW = simulated && K.titleY < 200 ? W - 80 - 80 - 300 - 30 : W - 160;  // keep clear of the DEMO stamp (top right)
  g.fillStyle = INK; g.textAlign = "left"; fitLine(g, L.title, 80, K.titleY, titleW, 800, 72, 44);
  const cols = n >= 5 ? 3 : 2, rows = Math.ceil(n / cols), gap = 24, labelH = cols === 3 ? 96 : 108;
  const tileW = (W - 160 - gap * (cols - 1)) / cols;
  const photoH = Math.min(tileW, (K.gridB - K.gridY - rows * labelH - gap * (rows - 1)) / rows);
  const imgs = await Promise.all(list.map((p) => (p.coverSrc ? loadImg(p.coverSrc).catch(() => null) : null)));
  list.forEach((p, i) => {
    const r = Math.floor(i / cols), inRow = Math.min(cols, n - r * cols), col = i % cols;
    const rowW = inRow * tileW + (inRow - 1) * gap, x0 = (W - rowW) / 2 + col * (tileW + gap), y0 = K.gridY + r * (photoH + labelH + gap);
    g.save(); roundRect(g, x0, y0, tileW, photoH, 22); g.clip();
    if (imgs[i]) cover(g, imgs[i], x0, y0, tileW, photoH); else { g.fillStyle = "#f0e4d6"; g.fillRect(x0, y0, tileW, photoH); }
    g.restore();
    g.fillStyle = INK; fitLine(g, p.name || "Friend", x0 + 4, y0 + photoH + 48, tileW - 8, 800, cols === 3 ? 40 : 48, 26);
    g.fillStyle = MUTED; fitLine(g, p.factsText || "", x0 + 4, y0 + photoH + 90, tileW - 8, 500, cols === 3 ? 25 : 30, 20);
  });
  let qrImg = null;
  if (qrSrc) { try { qrImg = await loadImg(qrSrc); } catch { /* skip */ } }
  const qx = W - 80 - K.qr, textW = qrImg ? qx - 18 - 40 - 80 : W - 160;
  g.fillStyle = ACCENT; fitLine(g, L.cta, 80, K.ctaY, textW, 800, 54, 34);
  g.fillStyle = INK; g.font = `500 34px ${FONT}`;
  wrap(g, costPerDay > 0 ? L.day(10, Math.floor(100 / costPerDay) / 10) : L.every, 80, K.itemY, textW, 44, 3);
  if (qrImg) drawQR(g, qrImg, qx, K.qrY, K.qr, (T[lang] || T.en).scan);
  const foot = [shelter.name, shelter.handle].filter(Boolean).join("  ·  ");
  if (foot) { g.fillStyle = MUTED; fitLine(g, foot, 80, K.footY, qrImg ? qx - 18 - 30 - 80 : W - 160, 500, 32, 22); }
  if (K.band) { g.fillStyle = ACCENT; g.fillRect(0, H - 18, W, 18); }
  if (simulated) demoStamp(g, W, (T[lang] || T.en).demo);
  return c;
}

export const canvasToBlob = (c, type = "image/png", q) => new Promise((r) => c.toBlob(r, type, q));
export const canvasToBlobURL = (c) => new Promise((r) => c.toBlob((b) => r(URL.createObjectURL(b)), "image/png"));
