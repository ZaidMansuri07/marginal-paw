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
| First visit download | about 26 MB (41 MB if the host does not compress) | The photo model (22.6 MB) and the WASM engine (14.9 MB, compresses to 3.9 MB). Cached after the first visit. |

Measured on our own files on 16 Dec 2026 (`gzip -6`). The photo model barely compresses (22.6 → 20.5 MB).

## 2. Taking gifts: the shelter's own payment method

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

## 3. What we did not count

- The shelter's own time (taking photos, posting).
- Mobile data for the donor (about 26 MB on first visit; most donors only see the shared card picture, which is small).
- Bank account opening or SSM registration costs. Many shelters already have these.
- Tax-exempt receipts (only some registered charities can issue them; the app does not).
