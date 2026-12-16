// "Next 10 months, at least" forecast. A Monte Carlo over ranges the shelter can see and change: an ESTIMATE,
// never a promise. Once the shelter has 2+ months of its own counted gifts, it can switch to its own history
// (each simulated month = one of its real months, drawn at random). Apache-2.0.
function rng(seed) {  // small deterministic PRNG so the same inputs give the same card
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}
const uni = (r, lo, hi) => lo + (hi - lo) * r();
function normal(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
function poisson(r, lam) {
  if (lam <= 0) return 0;
  if (lam > 40) return Math.max(0, Math.round(lam + Math.sqrt(lam) * normal(r)));
  const L = Math.exp(-lam); let k = 0, p = 1;
  do { k++; p *= r(); } while (p > L);
  return k - 1;
}
const pct = (arr, q) => { const a = [...arr].sort((x, y) => x - y); return a[Math.min(a.length - 1, Math.floor(q * a.length))]; };

// a = { months, visitors:[lo,hi], giveShare:[lo,hi] (0-1), gift:[lo,hi] RM, listingsPerMonth, flaggedShare, careDays, costPerDay }
export function forecast(a, history = null, runs = 4000) {
  const r = rng(12345);
  const totals = [], byMonth = Array.from({ length: a.months }, () => []);
  for (let k = 0; k < runs; k++) {
    let cum = 0;
    const vis = uni(r, ...a.visitors), share = uni(r, ...a.giveShare), avg = uni(r, ...a.gift);
    const sigma = 0.6, mu = Math.log(avg) - sigma * sigma / 2;  // gift sizes: lognormal with mean = avg
    for (let m = 0; m < a.months; m++) {
      let month = 0;
      if (history && history.length >= 2) month = history[Math.floor(r() * history.length)];
      else {
        const donors = poisson(r, vis * Math.exp(0.2 * normal(r)) * share);
        for (let d = 0; d < donors; d++) month += Math.exp(mu + sigma * normal(r));
      }
      cum += month; byMonth[m].push(cum);
    }
    totals.push(cum);
  }
  const need = a.listingsPerMonth * a.months * a.flaggedShare * a.careDays * a.costPerDay;
  return {
    atLeast: pct(totals, 0.1), likelyLo: pct(totals, 0.25), likelyHi: pct(totals, 0.75), median: pct(totals, 0.5),
    curve: byMonth.map((v) => ({ p10: pct(v, 0.1), p50: pct(v, 0.5), p90: pct(v, 0.9) })),
    petsToHelp: a.listingsPerMonth * a.months * a.flaggedShare, need,
    chanceCovered: need > 0 ? totals.filter((t) => t >= need).length / runs : null,
    mode: history && history.length >= 2 ? `your own ${history.length} months` : "the ranges below",
  };
}

// counted gifts -> list of monthly totals (only full months with at least one gift)
export function monthlyHistory(gifts) {
  const m = new Map();
  for (const g of gifts) { const d = new Date(g.at), k = `${d.getFullYear()}-${d.getMonth()}`; m.set(k, (m.get(k) || 0) + g.amount); }
  return [...m.values()];
}
