# What Marginal Paw costs a shelter

Checked 16 Dec 2026. Fees change often, and several numbers below come from third-party
blogs. **A shelter must confirm the fee with its own bank or gateway before relying on it.**
This page gives no financial advice. It only shows what is publicly listed.

## 1. Running the app: RM 0

| Item | Cost | Why |
|---|---|---|
| Hosting (Cloudflare Pages, free plan) | RM 0 | Static files only. No server, no database. Free plan: 25 MiB max per file, 20,000 files per site ([limits](https://developers.cloudflare.com/pages/platform/limits/), [changelog](https://developers.cloudflare.com/changelog/product/pages/)). Our largest file is 22.6 MB. |
| Model running (AI) | RM 0 | The photo model and the adoption model run **inside the visitor's browser**. No cloud GPU, no API key, no per-photo bill. |
| Data storage | RM 0 | Campaigns, gifts and settings stay in the shelter's own browser (`localStorage`). Backup = a JSON file the shelter downloads. |
| First visit download | 1.7 MB, plus about 23 MB once when photos are first added | The photo model and the WASM engine come from jsDelivr (20.4 MB + 2.8 MB as sent). If this site's own copy wins the race, it is 22.6 MB + 3.6 MB. Cached after that. |

Measured on the live site on 16 Dec 2026 (bytes as sent over the network). See section 2 for the full numbers.

## 2. Cost per 1,000 users

A "user" here is a shelter worker or rescuer who opens the app. Donors do not need to open
the app: they see the sponsor card on Instagram and pay the shelter's own QR. So donors
add no cost and no traffic for us.

### Money to run it

| Item | 1,000 users a month | 100,000 users a month | How we know |
|---|---|---|---|
| Hosting and bandwidth (Cloudflare Pages, free plan) | RM 0 | RM 0 | Free plan lists unlimited static requests and bandwidth ([Pages](https://pages.cloudflare.com/), [limits](https://developers.cloudflare.com/pages/platform/limits/)) |
| Photo model files (jsDelivr) | RM 0 | RM 0 | No bandwidth or request limits for users who follow its rules ([terms](https://jsdelivr.com/terms/terms-of-use)). If jsDelivr fails, the app uses this site's copy. |
| Servers, GPUs, AI APIs | RM 0 | RM 0 | There are none. Both models run in the browser. Our tests saw no user data sent out. |
| Database | RM 0 | RM 0 | Data stays in the shelter's own browser. |
| Our cut of gifts | RM 0 (0%) | RM 0 (0%) | Money goes straight to the shelter's own QR or link. |
| **Total** | **RM 0** | **RM 0** | |

Risk: free plans can change. The app is plain static files, so it can move to another static host without code changes.

### Data per user (measured on the live site, 16 Dec 2026)

| Step | Data | How it was measured |
|---|---|---|
| First visit (no photos yet) | 1.7 MB | Headless Chrome, bytes sent over the network |
| First time photos are added (once) | + 23.2 MB from jsDelivr (+ 26.1 MB if this site's copy wins) | Size as sent: model 20.4 MB + engine 2.8 MB (brotli) |
| Return visit | 0.01 MB | 8 files answered "not changed", the rest came from the cache |
| Each photo | 0 MB | Photos never leave the device |

So 1,000 new users need about **25 GB** in total, served free. After that, 20 visits each by
1,000 users add only about 0.2 GB.

### What a user pays in mobile data (assumption, not measured)

Listed 2026 Malaysian prepaid plans work out to roughly **RM 0.18 – 0.63 per GB** (our own division:
200 GB for RM 35 and 40 GB for RM 25 at [CMLink](https://newswav.com/article/rm25-for-40gb-rm35-for-200gb-china-mobile-just-landed-in-malaysia-with-aggr-A2604_zZxQiY),
50 GB for RM 28 at [U Mobile](https://my.priceshop.com/en/news/u-mobile-ultra-prepaid-unlimited-speed-up-to-500gb-quota-from-rm28-month)).

| | One user | 1,000 users |
|---|---|---|
| One-time 25 MB on mobile data | about 0.5 – 1.6 sen | about RM 4.50 – 15.75 (spread over their own plans) |
| On Wi-Fi | RM 0 | RM 0 |

Phone time: about 0.6 – 1.1 s per photo on a mid-range Android phone, 0.13 – 0.34 s on a laptop (measured).

### Money raised per 1,000 people who see a card (example only)

We have **no measured donation numbers yet**, so this is a formula, not a forecast:

> money to the shelter = people who see the card × share who give × average gift − bank fee

| Share who give (made-up input) | Average gift (made-up input) | Fee | Shelter gets per 1,000 viewers |
|---|---|---|---|
| 0.5% | RM 20 | 0% DuitNow QR | RM 100 |
| 1% | RM 20 | 0% DuitNow QR | RM 200 |
| 1% | RM 20 | RM 1 flat FPX | RM 190 |

The pilot will replace the made-up inputs with real ones from the shelter's own gift records.

## 3. Taking gifts: the shelter's own payment method

Marginal Paw **never holds money**. Each shelter adds its own DuitNow QR picture or its own
payment link. The donor pays the shelter directly. The shelter then records the gift in the app.

So the only fee is whatever the shelter's bank or gateway already charges.

### What a RM 10 gift costs the shelter (rough)

| How the donor pays | Listed fee | Shelter receives from RM 10 | Source |
|---|---|---|---|
| Static DuitNow QR, CIMB SME promo | 0% MDR "until further notice" (eligible SMEs) | RM 10.00 | [CIMB notice](https://www.cimb.com.my/en/business/important-notices/2026/extension-of-static-qr-promotional-rate-2026.html) |
| DuitNow QR, RHB merchant from 26 Oct 2026 | 0.35% (account/e-wallet funded), 0.60% (credit card) | RM 9.94 – 9.97 | [Newswav](https://newswav.com/article/rhb-to-charge-merchants-up-to-0-60-on-duitnow-qr-payments-A2610_CEzHzu) |
| TNG-issued merchant QR | 0.5% | RM 9.95 | [Yahoo MY](https://malaysia.news.yahoo.com/pay-more-scan-tng-ewallet-064200057.html) |
| DuitNow QR via HitPay | 1.2% | RM 9.88 | [HitPay](https://hitpayapp.com/blog/qr-payment-gateway-malaysia-comparison) |
| FPX via toyyibPay | about RM 1.00 per payment | RM 9.00 | [Billplz blog](https://main.billplz.com/blog/products/toyyibpay-billplz-payment-gateway-comparison) |
| FPX via Billplz Basic | RM 1.25 per payment | RM 8.75 | [Billplz blog](https://main.billplz.com/blog/products/toyyibpay-billplz-payment-gateway-comparison) |
| Card / FPX via Stripe Malaysia | about 3% + RM 1 (third-party figure) | about RM 8.70 | [WorldFirst](https://www.worldfirst.com/my/blog/business-bank-insights/stripe-malaysia/), [Airwallex](https://www.airwallex.com/my/blog/fiuu-vs-stripe) |

Other overviews used: [cravingsinmalaysia (QR MDR)](https://www.cravingsinmalaysia.com/duitnow-qr-merchant-fees-mdr/),
[cravingsinmalaysia (gateways)](https://www.cravingsinmalaysia.com/payment-gateways-malaysia-fees/),
[superai.com.my](https://superai.com.my/compare/malaysian-payment-gateways-small-business/),
[HitPay 2026 fees](https://hitpayapp.com/my/blog/payment-processing-fees-malaysia-2026),
[theenterpriseworld](https://theenterpriseworld.com/malaysias-duitnow-qr/).

Note: a viral poster in Oct 2026 claimed consumers would pay a fee for every QR scan. The Ministry
of Finance said on 18 Oct 2026 that the poster was false. Fees above are charged to the
**merchant** (the shelter), not the donor.

### What this means

| Gift size | Best choice | Why |
|---|---|---|
| RM 5 – RM 50 | The shelter's own **DuitNow QR** | A flat RM 1 fee eats 10–20% of a small gift. A percentage fee of 0–0.6% does not. |
| RM 100+ | QR or FPX both fine | A RM 1 flat fee is 1% or less. |
| From abroad | A gateway that takes cards (Stripe, HitPay, Billplz cards) | DuitNow QR is for Malaysian bank and e-wallet users. |

Two tips the app gives shelters:
1. Put the QR on the sponsor card, so a donor can pay from the Instagram story directly.
2. Encourage RM 10 / RM 30 monthly rather than many RM 2 gifts. Fewer payments mean fewer fixed fees.

## 4. What we did not count

- The shelter's own time (taking photos, posting).
- Mobile data for the donor. Donors only see the shared card picture on Instagram, which is small; they do not need to open the app.
- Bank account opening or SSM registration costs. Many shelters already have these.
- Tax-exempt receipts (only some registered charities can issue them; the app does not).
