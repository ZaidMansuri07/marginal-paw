# Results log (for the notebook and writeup)

All AdoptionSpeed numbers: 5-fold StratifiedGroupKFold grouped by RescuerID (no rescuer in both train and
validation). "QWK tuned" = cut-points tuned on one random half and scored on the other half (no peeking).

## Pawpularity (photo popularity, 9,912 photos, 5-fold, RMSE lower is better)
| Model | RMSE |
|---|---|
| Predict mean | 20.59 |
| Ridge / LightGBM on the 12 binary photo flags | 20.59 (no signal; every flag correlation < 0.03) |
| Ridge on CLIP ViT-B/32 embeddings (alpha=3), near-duplicate photos grouped in folds | **17.87** |
Near-duplicates: 267 photos in multi-photo clusters at cosine > 0.95; grouping them changed RMSE by < 0.01.

## AdoptionSpeed (14,993 pets, QWK higher is better)
| Model | RMSE | QWK plain | QWK tuned |
|---|---|---|---|
| Predict mean | 1.177 | 0.000 | 0.000 |
| LightGBM, random split (LEAKY: same rescuer in train and val) | 1.037 | 0.333 | 0.446 |
| LightGBM, rescuer-grouped | 1.074 | 0.269 | 0.386 |
| LightGBM categorical (breed/state/colour as categories) | 1.073 | 0.280 | 0.391 |
| XGBoost | 1.075 | 0.270 | 0.383 |
| CatBoost | 1.077 | 0.274 | 0.381 |
| Average of 4 tabular models | 1.071 | 0.275 | 0.394 |
| LGB categorical + predicted Pawpularity (mean/max/first photo) | 1.050 | 0.328 | 0.426 |
| same, Pawpularity model retrained WITHOUT photos overlapping the adoption set | 1.049 | 0.332 | **0.430** |
| LGB categorical + Pawpularity + CLIP PCA (32 mean + 16 max, PCA fit per fold) | 1.040 | 0.344 | 0.447 |
| same, overlap-free Pawpularity model | 1.041 | 0.345 | **0.446** |
| Average of LGB/XGB/CatBoost + Pawpularity + CLIP PCA | 1.039 | 0.341 | 0.449 |

Overlap check: 0.23% of adoption photos are near-identical (cosine > 0.99) to a Pawpularity photo; 3% at > 0.95.
Removing the 1,541 overlapping Pawpularity photos from the Pawpularity model did not reduce the gain.

## Small phone-friendly photo model: MobileCLIP2-S0 (11.4M image params; ~46 MB fp32, ~12-23 MB compressed)
Same folds, same overlap-free Pawpularity procedure as CLIP B/32 (Dec 16, 2026, overnight run).
| Task | CLIP B/32 (~350 MB) | MobileCLIP2-S0 | Notes |
|---|---|---|---|
| Pawpularity RMSE (dup-grouped) | 17.87 | **18.12** (alpha=3) | baseline 20.59 |
| Adoption QWK tuned, LGB cat + Pawpularity | 0.430 | **0.424** | tabular-only 0.391 |
| Adoption QWK tuned, LGB cat + Pawpularity + PCA | 0.446 | **0.431** | |
| Adoption QWK tuned, average of 3 models + all photo features | 0.449 | 0.435 | |
The small model keeps about 70-75% of the photo gain (+0.040 vs +0.055 QWK over tabular-only).
The Pawpularity-only version keeps +0.033 and needs just one number per photo (simplest app).

## Browser model files: ONNX export and compression (Dec 16, 2026, 05:30-06:05)
Scripts: `12_export_onnx.py` (fp32 export), `12c_shrink_onnx.py`, `12d_int8_mixed.py`, `13_check_deployed_onnx.py`.
"Deployed RMSE" = Pawpularity ridge trained on PyTorch fp32 embeddings, evaluated on embeddings produced by the
ONNX file itself (same duplicate-grouped 5 folds), i.e. exactly what the browser would compute.
| File (app/models) | Size | gzip | cos vs fp32 (9,912 photos) min / mean | Deployed RMSE |
|---|---|---|---|---|
| `mclip2s0_image_fp32.onnx` | 45.6 MB | 42.3 MB | 1.0000 / 1.0000 | 18.122 |
| `mclip2s0_image_fp16.onnx` (fp16 weights, fp32 maths) | 23.0 MB | 21.2 MB | 1.0000 / 1.0000 | **18.122** |
| `mclip2s0_image_int8_mixed.onnx` (int8 weights, 8 most sensitive kept fp16) | **12.0 MB** | **10.2 MB** | 0.9861 / 0.9962 | **18.136** |
Reference: PyTorch fp32 = 18.122; no-photo baseline = 20.59. The 12 MB file loses 0.014 RMSE (under 1% of the photo gain).
CPU speed (ONNX Runtime, laptop): ~37 ms/photo fp32 and fp16 (2 threads); int8-mixed ~32 ms/photo (4 threads).

What failed, and why (kept in `app/models/_rejected/`, for the writeup's honesty section):
- onnxconverter-common full fp16 conversion: first try did not load (Cast type mismatch); with ops blocked it hung >2 h.
  Fix: store weights as fp16 and Cast back to fp32 at load time (no accuracy change, half the size).
- int8 dynamic (ConvInteger): cos ~ -0.06. int8 static QDQ, calibrated on 160 photos: cos 0.24 and 2x slower
  (activation outliers in the reparameterized conv/attention blocks).
- int8 weight-only on every layer: cos 0.975. A one-layer-at-a-time scan showed a few layers dominate the error
  (stage-3 positional conv, the stage-1/2 downsample convs, the stem); keeping the top 8 in fp16 gives cos 0.996.
- onnxruntime 1.32 bug: `CalibMaxIntermediateOutputs` throws calibration batches away instead of merging them.

**Preprocessing the browser must copy exactly** (pretrained cfg `dfndr2b`): resize shortest side to 256 (bilinear,
antialias), centre-crop 256x256, RGB scaled to 0-1, **no mean/std normalisation**, NCHW float32, input name `pixels`,
output `embedding` (already L2-normalised, 512-d). `open_clip` with `pretrained=None` silently uses OpenAI-CLIP
mean/std + bicubic instead: wrong for this model (caught and fixed in 12c/13 before any number was recorded).

Recommendation: ship `mclip2s0_image_int8_mixed.onnx` (12 MB, ~10 MB download) as the default; keep the fp16 file
(23 MB, zero loss) as a fallback. Both fit the <= 25 MB budget. Not yet measured: adoption QWK with int8-mixed
embeddings (expected change is tiny given cos 0.996), and speed inside onnxruntime-web (WASM) on a phone.

## Licence-safe photo model (Dec 16, 11:00 - ) - replaces MobileCLIP2-S0
Why: MobileCLIP2 (and MobileCLIP v1) weights use the Apple AMLR licence = "Research Purposes" only, excluding
"use in any commercial product or service". Winning entries must be MIT/Apache code handed to PetFinder.my and
shelters, so the shipped photo model must have a permissive licence. MobileCLIP numbers stay as a research comparison.
Licences checked on the Hugging Face model pages (Dec 16, 2026). Script 15, same duplicate-grouped folds,
StandardScaler + ridge, alpha picked from a grid (as for every other backbone).
| Backbone | Licence | Image params | Pawpularity RMSE | Picks more popular of 2 photos |
|---|---|---|---|---|
| **DINOv2 ViT-S/14** (facebook/dinov2-small), CLS + mean patch, 768-d | **Apache-2.0** | 22M | **17.754** | **66.8%** |
| MobileNetV4 conv-medium (timm, ImageNet-1k) | Apache-2.0 | 9.7M | 18.189 | 64.6% |
| TinyCLIP ViT-8M (wkcn, YFCC15M) | MIT | 8M | 19.005 | 61.4% |
| DINOv2 + TinyCLIP concatenated | - | 30M | 17.785 | - |
| (ref) MobileCLIP2-S0 | Apple AMLR (research only) | 11.4M | 18.122 | 65.1% |
| (ref) OpenAI CLIP ViT-B/32 | MIT | 88M | 17.87 | 66.0% |
DINOv2-small beats every earlier model, including the 4x bigger CLIP B/32. Chosen as the shipped backbone.

Browser files (script 17; deployed RMSE = ridge trained on PyTorch embeddings, scored on each ONNX file's
embeddings of all 9,912 photos, same folds):
| File (app/models) | Size | gzip | cos vs PyTorch min / mean | Deployed RMSE |
|---|---|---|---|---|
| `dinov2_s_image_fp32.onnx` | 86.7 MB | - | 1.0000 / 1.0000 (200 photos) | = PyTorch 17.754 |
| `dinov2_s_image_fp16.onnx` (fp16 weights) | 43.7 MB | - | 1.0000 / 1.0000 | 17.754 |
| **`dinov2_s_image_int8_mixed.onnx`** (all big weights int8; no layer needed fp16) | **22.6 MB** | **20.5 MB** | 0.9945 / 0.9989 | **17.761** |
Unlike MobileCLIP, plain int8 weight-only already gives cos 0.999 (ViT weights quantize easily).
Browser preprocessing for DINOv2: shortest side -> 256 (bilinear, antialias), centre-crop 224, RGB 0-1, then
ImageNet mean (0.485, 0.456, 0.406) / std (0.229, 0.224, 0.225). Output `embedding` = 768-d (CLS 384 + mean patch 384),
NOT normalised. Pawpularity scorer: `data/dinov2_s_ridge_clean.npz` (StandardScaler folded into coef/intercept,
alpha 3000, 1,541 overlapping photos removed), so score = embedding @ coef + intercept.

AdoptionSpeed with DINOv2 photo features (script 16 embeddings via the fp32 ONNX file, then script 09, LGB categorical,
rescuer-grouped 5-fold, QWK tuned):
| Photo features | No photos | MobileCLIP2-S0 | **DINOv2-small** | CLIP B/32 (clean) |
|---|---|---|---|---|
| + predicted Pawpularity | 0.391 | 0.424 | **0.435** | 0.430 |
| + Pawpularity + embedding PCA | 0.391 | 0.431 | **0.439** | 0.446 |
DINOv2 keeps ~87% of CLIP B/32's photo gain with full features (+0.048 vs +0.055) and beats it with the
Pawpularity-only features, at a 22.6 MB licence-safe file.
MobileCLIP files moved to `research_only_do_not_ship/` so they can never be shipped or committed by accident.

### Real phone test (Dec 16, 13:10; tools/phone_bench, onnxruntime-web 1.31.1, page served over USB adb reverse)
Phone: OPPO CPH2371 (MediaTek MT6877, 8 cores, 8 GB RAM), Android 13, Chrome. Model: dinov2_s_image_int8_mixed.onnx.
| Backend | Model load | Per photo (warm median) | First photo | Preprocess (canvas) |
|---|---|---|---|---|
| WASM, 4 threads (works on every phone) | 2.4 s | **1.14 s** | 1.4 s | 33 ms |
| WebGPU (newer Chrome/Android) | 4.9 s | **0.42 s** | 1.1 s | 120 ms |
Phone output vs Python (same 3 photos): cos 0.990 / 0.996 / 0.998, Pawpularity score within 0.8 points.
The small gap is canvas resizing vs PIL; can be closed later by resizing in JS the same way as training.
`session.disable_quant_qdq = "1"` folds the int8 weight unpacking at load (laptop: 57 -> 42 ms/photo, identical
output; phone: ~7% faster). Laptop for comparison: ~140 ms/photo in the browser, 42 ms in Python ORT.
First-visit download: model 20.5 MB gzip + runtime 3.9 MB gzip (WASM) or ~7 MB (WebGPU build) -> load the model
only when the photo feature is used, and cache it (HTTP cache / service worker).

## App-inputs-only adoption model: train-serve skew fixed (scripts 18, 19; Dec 16 afternoon)
The live app cannot get Google Cloud NL sentiment (paid API) or rescuer_count (needs the rescuer's whole history,
counted inside this snapshot), and a 20k-term text vocabulary is heavy for a phone. Same folds, DINOv2 photo features:
| Variant | RMSE | QWK tuned | Stuck AUC | Top-20% flagged really stuck |
|---|---|---|---|---|
| A all inputs (not usable in the app) | 1.043 | 0.439 | 0.785 | 62.2% |
| B no Google sentiment (+ free local sentence count) | 1.043 | 0.428 | 0.785 | 62.0% |
| C B + no rescuer_count | 1.054 | 0.420 | 0.765 | 59.4% |
| D C + text vocabulary 5,000 | 1.051 | 0.427 | 0.767 | 60.3% |
| **E C + text vocabulary 2,000 = SHIPPED** | **1.052** | **0.426** | **0.769** | **60.1%** (2.1x chance) |
Plain accuracy of E: exact class 37.2%, within one class 79.2% (A: 37.9% / 79.3%).
Honest cost of using only app inputs: -0.013 QWK, -0.016 AUC, -2 points on the stuck flag; most of it is
rescuer_count. Integration note for PetFinder.my: their platform knows each rescuer's listing count, so an
integrated version could add it back (+0.02 AUC).

Export (script 19, app/models): adoption_lgbm.json 0.83 MB (0.29 gzip), text_svd.json 0.80 MB (0.25 gzip),
photo_heads.json 0.82 MB (0.34 gzip), adoption_meta.json (cut-points, stuck threshold = 80th percentile of OOF,
feature formulas). Verified by a plain re-implementation that reads only the JSON: tree logic max diff 2e-8;
end to end on 300 pets mean diff 1e-4, 0 class changes; PCA from JSON max diff 5e-5.

## Web app v0 (Phase 4, Dec 16) - runs locally, not hosted yet
Files: app/index.html, css/app.css, js/ (app, scorer, photo, store, forecast, cards), models/, vendor/ort/ (ONNX Runtime
Web 1.31.1, WASM only). No build step, no server code, no tracking; everything a shelter enters stays in its browser.
Tested in the built-in Chromium browser (local server tools/serve_app.py, competition photos used LOCALLY only):
- Photo model: downloads once with a progress bar (~23 MB), then cached; 4 threads when the host sends the COOP/COEP
  headers (app/_headers does this on Cloudflare Pages / Netlify).
- Pet check on upload: cat photos passed and pre-filled "Cat"; a Windows wallpaper got "We could not see a cat or dog"
  with Keep anyway / Remove. Best-cover pick marked with a star; the cover what-if says "barely changes" when < 3 points.
- Same photo, browser vs Python: appeal score 29.1 vs 29.8 (average miss of the model is about 13).
- Result screen: "Needs a boost" badge, percentile among past listings, and a calibrated sentence from
  calibration.json (by tenth of predicted risk, 5% to 69% of past listings really waited 100+ days; monotonic),
  tips with real numbers from past listings, and a kitten warning (from the fairness check).
- Campaign page, simulated gift with opt-in name, impact counter (RM 10 at RM 4/day = 2 days; days are always
  rounded DOWN), thank-you post (names only with permission, groups by how often people gave, never amounts,
  DEMO stamp), 9:16 sponsor card, share message, CSV export, 10-month forecast (defaults: at least RM 377 in
  9 of 10 futures; 3% chance of covering RM 2,400 of care for ~20 pets).
- Rules checked in Node (tools/js_check/rules_check.mjs): 18/18 pass: name filter (links, phone numbers, rude
  words incl. Malay), 3 gifts per minute, large / burst / same-name gifts held for the shelter and not counted,
  forecast sanity. Phone-size layout (375 px) checked. No console errors.
Not done yet: own or licensed demo photos, hosting, real shelter feedback, WebGPU option, accessibility pass.

## Web app v1: real pilot mode (Dec 16, evening) - ready to deploy, not hosted yet
- Two modes. Demo: give buttons are simulated. Real pilot: donors pay the shelter directly (its own DuitNow QR, bank
  or link); the shelter records each gift (amount, date, how, opt-in name, private note). Demo gifts are deleted on
  switching and never count in real mode. The app never holds or moves money.
- Pictures: story 9:16 (all text and the QR inside the Instagram safe zone, y 250-1670) and feed 4:5, in English or
  Bahasa Malaysia, with the shelter's QR in a white box; thank-you post also carries the QR.
- Captions in EN + BM: facts, "RM 10 = 2.5 days" (rounded down), how to pay, payment reference = pet name, and a
  payee-name check (fake shelter QR codes are a known scam in Malaysia: The Star, Jan 2024).
- Backup/restore as one JSON file (177 KB for 1 pet + QR, round trip exact); pictures in IndexedDB; asks the browser
  for persistent storage in real mode.
- labels.json cut to the IDs the model uses (notebook/24): 10,600 swaps of unlisted breeds/states, 0 prediction change.
- Security: strict Content-Security-Policy, COOP/COEP, Permissions-Policy in app/_headers; the local server now sends
  the same headers. CSV export defuses spreadsheet formulas.
- Checks: JS PORT VERIFIED, LABELS VERIFIED, RULES VERIFIED (34/34: pilot counting, link cleaning, CSV, captions).
  Browser: full shelter flow (photo -> campaign -> real mode -> QR -> 3 gifts -> cards EN/BM -> thank-you -> backup ->
  delete all -> restore), phone width 375 px, built dist/ with CSP: 4 threads, no console errors.
- Costs: docs/COSTS.md (RM 0 per 1,000 or 100,000 users; 1.7 MB first visit + ~23 MB photo model once, 0.01 MB return visit, measured; gift fees by payment method, sources dated 16 Dec 2026).

## JavaScript port of the app model (scripts 22 + tools/js_check, Dec 16)
app/js/scorer.js (no dependencies) re-implements text features, photo features, the 700 trees and the pet check.
Checked in Node against reference answers built from the TRAINING code paths (sklearn's own tokeniser, the
training feature formulas, the tree walker verified vs LightGBM): 200 real pets + 6 made-up edge cases (empty
description, Malay + Chinese + emoji, accents and combining marks, only spaces, no photos, unseen breed/state):
worst feature difference 9e-14, prediction difference 0, class changes 0. Pet check: 300 photos, 0 differences.
Speed in Node: 0.4 ms per pet, 0.8 ms per pet check.

## "No cat or dog found" photo check (script 20, Dec 16 afternoon)
Meta's ImageNet classifier for the same backbone (facebook/dinov2-small-imagenet1k-1-layer, Apache-2.0) reads the
same 768 numbers our ONNX model outputs, and its backbone weights are bit-identical to the shipped dinov2-small.
So the check is one extra 1000x768 layer in JavaScript: pet_head.bin, 0.78 MB (int8 per row), no second photo model.
| Rule | Real listing photos flagged | Non-pet images caught (42: Windows wallpapers + blank/noise/text) |
|---|---|---|
| Summed dog+cat probability < 0.10 (first try) | 1.47% - mostly kittens in cages/boxes | 88% |
| **A dog/cat class in the top 10 of 1000 guesses + blank check (SHIPPED)** | **0.52%** (adoption), 0.38% (Pawpularity) | **97.6%** (41/42) |
Looked at the photos: of the flagged listing photos about half truly show no pet (vaccination cards, carriers,
litter boxes, crowds, a cartoon); the rest are mostly tiny kittens. So the app asks "use this photo anyway?" and
never blocks. Only 0.06% of pets have every photo flagged. The one miss was a smooth colour gradient.
Bonus with real labels: dog vs cat from the first photo matches the listing 94.7% (dogs 99.8%, cats 88.8%); when
the check is sure (87% of pets) 98.3%, so the app pre-fills Dog/Cat only then. int8 vs fp32 head: pass/flag
differs on 5 of 58,311 photos. The wallpapers were a local test only and are not shipped.

## Same budget proof, error analysis and fairness (script 21, shipped model E, Dec 16)
All numbers are on never-seen pets (rescuer-grouped out-of-fold); 95% ranges from resampling whole rescuers 2,000x.
**1. A shelter can sponsor 20% of its pets. How many truly stuck pets (not adopted in 100 days) does it reach?**
| How the 20% are chosen | Really stuck among chosen | 95% range | vs random |
|---|---|---|---|
| **Our model (app inputs only)** | **60.1%** | 56.5-64.0% | **2.15x** (2.04-2.26) |
| Best simple rule: adults (1 yr+) with few photos | 41.5% | 38.7-44.6% | 1.48x |
| Oldest pets first | 39.8% | 37.4-43.0% | 1.42x |
| Fewest photos first | 36.1% | 32.3-40.0% | 1.29x |
| Shortest description first | 32.4% | 26.9-37.7% | 1.16x |
| Random pick | 28.0% | 25.7-30.4% | 1.00x |
Per 100 sponsored pets: **60 truly stuck pets reached vs 41 with the best no-ML rule vs 28 at random**
(model minus best rule +18.6 points, 95% range +15.8 to +21.5).
**2. Inside one shelter (how the app is used):** 200 rescuers with 10+ pets (5,972 pets) each pick their own top
20%: 34.1% really stuck vs 17.5% if each picked at random = **1.95x**; ranking quality inside a shelter AUC 0.779.
(Big rescuers' pets get stuck less often overall, hence the lower rates.)
**3. Fairness / subgroups** (full table: docs/fairness_subgroups.csv):
- Stigma check passed: in every group of 300+ pets, the share flagged is at or below the share that really gets
  stuck (highest flagged/stuck ratio 1.01, pets with 0 photos). Black pets: 28.1% really stuck, 19.7% flagged
  (same as average). Average error per group is ~0 (within +/-0.06) except 34 seriously injured pets.
- Missed help is the real gap: stuck kittens (0-3 months) are flagged only 18% of the time (overall 43%), cats
  33% vs dogs 51%, listed pure breeds 32%. Kittens usually go fast, so a stuck kitten looks "normal" to the model.
  App wording therefore says "not flagged does not mean safe"; a per-type ranking option is a possible fix.
**4. Biggest misses:** "surprise stuck" pets (predicted fastest 10%, really stuck, 77 pets) are 70% cats and mostly
listed pure breeds (32% mixed vs 58% overall). "Surprise fast" (predicted slowest 10%, adopted within a week, 70
pets) are older (median 12 months), have short descriptions (28 words) and are more often group listings.
**5. Confusion (rows = true class):** class 4 (stuck) found 46% of the time; "same day" (class 0, 3% of pets) is
never predicted. **Train vs never-seen gap:** RMSE 0.79 vs 1.05, stuck AUC 0.92 vs 0.77: the model memorises a lot,
which is exactly why every number we report is on never-seen rescuers only.

## Plain-language accuracy (script 14, all on never-seen pets/photos, Dec 16)
AdoptionSpeed classes 0-4 (shares 3/21/27/22/28%). Cut-points tuned on one half, applied to the other.
| Model | Exact class | Within 1 class | "Stuck" (class 4) AUC | Top 20% flagged that really got stuck |
|---|---|---|---|---|
| Guessing | 24-28% | - | 0.500 | 28.0% |
| No photos (LGB cat) | 36.4% | 76.7% | 0.761 | 59.4% |
| + MobileCLIP (research only) | 37.7% | 79.0% | 0.781 | 61.0% |
| **+ DINOv2-small (app model)** | **37.9%** | **79.3%** | **0.785** | **62.2%** (2.2x chance) |
| + OpenAI CLIP B/32 | 38.4% | 79.0% | 0.791 | 62.3% |

Pawpularity (1-100): guess-the-average misses by 15.43 on average; DINOv2 12.94 (MobileCLIP 13.32, CLIP B/32 13.11).
Given two photos, DINOv2 puts them in the right popularity order ~67% of the time (CLIP 66%, MobileCLIP 65%, coin 50%).
Product reading: the strongest, most honest claim is the "stuck pet" flag (61% of flagged pets really stall vs 28%),
not exact-class prediction.

## Photo warnings: dark, blurry, drawing/toy, other animal (scripts 26, 26b, 27, 29; Dec 16-17 night)
All heads are tiny linear layers on the same 768 photo numbers, so no extra model download (photo_checks.json, 41 KB).
**Dark:** brightness p95 of the 224 crop < 100 (even the brightest parts are dim). Flags 0.14% of Pawpularity photos.
**Blurry** (Pawpularity's human 'Blur' label, duplicate-grouped 5-fold): embedding alone AUC 0.86; + two sharpness
numbers from the 2x2-averaged grey crop (edge share, Laplacian variance) AUC 0.864-0.865. Browsers resize photos with
different filters, so the sharpness numbers are measured with both a bilinear and a Lanczos resize and every photo is
trained twice (once per filter): the warning differs between filters on 0.5% of photos; Chrome lands between the two.
Threshold set for 60% precision: warns on 3.8% of photos, 6 of 10 warned photos are marked blurry, catches 33% of them.
When a photo is dark, only the dark hint is shown.
**Drawing / toy / statue, other animal, no animal** (4-class head, script 29 `--parts kind`):
- Practice pictures (script 27, free licences only, credits.csv kept, never shipped or committed): Wikimedia Commons +
  Openverse. 1,995 drawings/paintings/cartoons/toys/statues of cats and dogs, 1,114 photos of other animals, 1,092
  everyday scenes. Real class: 4,000 listing photos from one half of the pets (split by PetID).
- Every picture, real ones included, is embedded by the SAME int8 ONNX file the browser runs (so the head cannot learn
  "PyTorch vs int8" instead of "real vs fake"). CV groups: same pet, and near-identical pictures (cos > 0.95).
- Head: 768 -> 128 (ReLU) -> 4, settings fixed in advance (alpha 0.03, seed 0); layer 1 stored int8 per hidden unit
  (photo_checks.json 145 KB). A warning needs probability >= 0.74, set so that 6,000 held-out listing photos of the
  OTHER half of the pets get <= 0.3% warnings. int8 vs float: 0 warning changes on held-out photos.
  JavaScript vs Python (tools/js_check/kind_check.mjs): 300 photos, worst probability difference 2e-8, 0 warning
  differences, 0.2 ms per photo.
| Never-seen pictures (CV) | Old "no cat/dog" check alone | Straight-line head | **Hidden-layer head (SHIPPED)** | App warning = old OR new |
|---|---|---|---|---|
| Real listing photos (6,000 held out) | 0.43% | 0.30% | 0.30% | **0.63%** |
| Real Pawpularity photos (3,000) | 0.37% | 0.10% | 0.07% | **0.43%** |
| Drawings, toys, statues (1,995) | 40% | 88% | 91% | **97%** |
| Other animals (1,114) | 63% | 86% | 87% | **96%** |
| No animal (1,092) | 93% | 82% | 82% | **98%** |
| AI-made cat/dog pictures from Commons (81, never trained on) | 19% | 47% | 63% | - |
| 42 non-pet test images (step 20: wallpapers, blank, noise, text) | 41 / 42 | - | 29 / 42 | **42 / 42** |
- Looked at missed drawings: realistic oil paintings, sculptures, hay-bale dogs, and some label noise (a real dog
  standing next to a statue, an old newspaper photo of real puppies).
- Browser check (Chrome, local test pictures, not counted): the hand drawing is flagged (fake_pet 1.00) and the app
  shows "looks like a drawing, cartoon, toy, statue or computer-made picture" with Keep anyway / Remove; none of 6
  real test photos (incl. a blurry and a dark one) is warned.
- Not an AI detector: about 6 in 10 AI-made pet pictures get a warning (mostly as "drawing"), so the app text says
  "computer-made picture" in the drawing warning and the footer says no warning does not prove a photo is real.

## Small photo model, 6.2 MB (TinyViT-5M distilled from DINOv2; scripts 28, 31; Dec 16-17 night) - not switched alone (see next section)
Goal: a 6-9 MB photo model with the same scores as the shipped 22.6 MB DINOv2-small file.
- Student: timm tiny_vit_5m_224.dist_in22k_ft_in1k (MIT, 5.3M params) + one linear layer to the same 768 numbers.
  Teacher: facebook/dinov2-small. Loss: standardised MSE + 2 (1 - cosine) + 0.5 KL on the pet-check head's 1000
  ImageNet classes. Trained 12 epochs on the 72,776 adoption photos (no labels used) on the laptop GPU, with a heat
  governor (GPU kept near 80 C, about 5 h). Pawpularity photos never used in training: they are the test.
- int8 file (same recipe as step 17, no tensor needed fp16): 6.17 MB (5.17 MB gzip), cosine vs fp32 mean 0.9988.
Scoreboard, all on the int8 file the browser would run, same folds as the shipped model:
| Measure | DINOv2-small int8 (shipped) | Small model int8 | |
|---|---|---|---|
| File size (as sent) | 22.6 MB (20.6 MB) | **6.17 MB (5.17 MB)** | 3.7x smaller |
| Laptop Chrome, 4 threads, per photo | 144 ms | **45 ms** | 3.2x faster |
| Pawpularity RMSE (lower is better) | 17.761 (PyTorch 17.754) | **17.751** | same / better |
| Picks the more popular of 2 photos | 66.8% (PyTorch) | 66.7% | -0.14 points, within noise |
| Adoption A (all inputs): RMSE / QWK / AUC / top-20% stuck | 1.043 / 0.439 / 0.785 / 62.2% | 1.042 / 0.442 / 0.786 / 62.3% | same / better |
| Adoption D (vocab 5,000) | 1.051 / 0.427 / 0.767 / 60.3% | 1.050 / 0.429 / 0.769 / 60.5% | same / better |
| Adoption E (SHIPPED variant) | 1.052 / 0.426 / 0.769 / 60.1% | 1.050 / 0.428 / 0.770 / 60.3% | stuck AUC +0.001 (95%: -0.002 to +0.004) |
| Pet check: real photos wrongly flagged (adoption / Pawpularity) | 0.52% / 0.39% | 0.49% / 0.25% | better |
| Dog vs cat from the first photo | 94.8% | 96.2% | better |
| Blur head AUC (warns 60% precision: catches) | 0.864 (33%) | 0.860 (36%) | about the same |
| 42 non-pet images, old check alone / with the new check | 41 / 42, 42 / 42 | 37 / 42, 41 / 42 | **worse** |
| App warning on drawings / other animals / no animal (best head each) | 97% / 96% / 98% | 84% / 77% / 87% | **worse** |
| AI-made pictures warned (new check alone) | 63% | 31% | **worse** |
Why: on pictures that are not pet photos the student's numbers agree poorly with DINOv2 (cosine 0.46 vs 0.91 on pet
photos): it only ever saw pet photos. A 3-epoch fine-tune with 1,863 general pictures (Openverse, near-copies of the
test pictures removed, script 28b) plus sketch/cartoon versions of pet photos raised that cosine to 0.61 but made
Pawpularity worse (17.776), so it was dropped.
**Decision: keep DINOv2 in the app.** The small model ties or beats it on every score, but catching wrong photos (a
promise made before switching: "every row") got clearly worse. Files are ready (data/distill/tinyvit5m: student_int8.onnx,
photo_checks.json; data/stu_tinyvit5m_*), so a switch is one model file + photo_checks.json + steps 19/23 with
BACKBONE=stu_tinyvit5m. Next idea if wanted: distil on many more general pictures (e.g. a COCO/ImageNet-size set).

## Small photo model + its own wrong-photo branch, 8.9 MB (scripts 32a-c; Dec 17) - in the app (not deployed yet)
Problem: the 6.2 MB student matched every score but caught fewer wrong photos (it only learnt from pet photos).
Fix: keep the student FROZEN and add a branch. The branch is a second copy of TinyViT-5M's last stage (2.6M parameters),
started from the original ImageNet-22k pretrained weights (they still know toys, drawings and other animals), reading the
student's stage-3 output, trained with labels (real pet / drawing-toy-statue / other animal / no animal) on listing
photos of the training half of the pets + the practice pictures (data/extra, never shipped), 1,200 steps. Version 2
(the one in the app, `32b --distill 0.5 --out v2`) also learns, through a training-only side head that is never
exported, to give DINOv2-small's numbers and pet-class scores for the same crop, on those photos and on 16 unlabelled
general pictures per batch; about 16 min per run on the laptop GPU with the heat limit. One ONNX file with two outputs ("embedding", "kind"), int8: **8.89 MB (7.66 MB gzip)**.
- The 768 numbers are byte-identical to the 6.2 MB file (max difference 0 on 6,000 held-out photos), so every score
  row of the previous section stays exactly as measured there.
- Fixed folds for every model (32a): StratifiedGroupKFold(5), groups = same pet + near-identical pictures (DINOv2
  cosine > 0.95). Every number below comes from the int8 file on the CPU (fold models for out-of-fold numbers).
- Settings chosen on fold 0 only: pretrained start (fold 0: 90/89/82% vs 87/84/76% from the student's own last stage);
  2 blocks (1 block: 85/85/75%, saves 1.2 MB, too weak); DINOv2 teaching (version 2, fold 0: 91/91/89%).
- Rules fixed before the test numbers: app probability = w x branch + (1 - w) x the step-29 MLP on the 768 numbers,
  w by out-of-fold accuracy; warning threshold = the same false-warning budget as the DINOv2 app (at most 0.63% of the
  6,000 held-out listing photos warned by the whole app); version 1 or 2 by out-of-fold accuracy.
  Version 1: w = 0.6, 93.45%. **Version 2: w = 0.9, 93.99% -> in the app** (threshold 0.495).
- Also reported (version 1): under step 29's own rule (kind check alone at most 0.3%), the branch alone gives 93 / 90 / 93% with
  0.52% false warnings, and the student's MLP alone 84 / 77 / 87% (previous section).
- Tried and dropped: richer features from inside the frozen student (mean/std of every stage) only reached
  78 / 74 / 64% (check alone); the information is not there without training.

| Measure (int8 files) | DINOv2-small (app until now) | 8.9 MB small model + branch | |
|---|---|---|---|
| File size (gzip) | 22.6 MB (20.5 MB) | **8.9 MB (7.7 MB)** | 2.5x smaller |
| Pawpularity RMSE / pairs | 17.761 (PyTorch 17.754) / 66.8% | 17.751 / 66.7% | same |
| Adoption E: RMSE / QWK / AUC / top-20% stuck | 1.052 / 0.426 / 0.769 / 60.1% | 1.050 / 0.428 / 0.770 / 60.3% | same / better |
| Dog vs cat (first photo) | 94.8% | 96.2% | better |
| "No cat or dog" check: real photos wrongly flagged | 0.52% / 0.39% | 0.49% / 0.25% | better |
| Blur head AUC (catches at 60% precision) | 0.864 (33%) | 0.860 (36%) | same |
| 42 non-pet images caught (whole app) | 42 / 42 | 41 / 42 | 1 wallpaper missed |
| App warning, all 4,201 wrong pictures (out-of-fold) | 4,069 (96.9%) | 4,069 (96.9%) | same |
| - drawings-toys-statues (1,995) | 1,937 (97.1%) | 1,945 (97.5%) | +8 |
| - other animals (1,114) | 1,064 (95.5%) | 1,068 (95.9%) | +4 |
| - no animal (1,092) | 1,068 (97.8%) | 1,056 (96.7%) | -12 |
| Real listing photos wrongly warned (held-out / Pawpularity) | 0.63% / 0.43% | 0.62% / 0.33% | same / better |
| AI-made pet pictures warned (81, a hint only) | 63% | 64% | same |
| Speed per photo, laptop Chrome, 4 threads (median of 25) | 120 ms | **45 ms** | 2.7x faster |
| JS = Python (wrong-photo check, 300 photos) | 2.4e-8, 0 changes | 2.2e-16, 0 changes | |
Same pictures, paired: no row differs by more than chance (paired sign test p = 0.43 / 0.71 / 0.09). Version 1 for the
record: 96.0% / 93.7% / 95.3%, 42 / 42, AI 59%. The missed wallpaper (Windows Spotlight img50) gets only 7% "real pet",
but its "not real" share is split between drawing (37%) and no animal (44%), so neither reaches the 0.495 threshold.
int8 vs fp32 branch: 0 warning changes on 1,000 held-out photos.
Browser test (laptop Chrome, local test photos): the drawing gets the drawing warning; real photos pass with the
right dog/cat; the blurry and dark copies get their warnings.
Script 21 re-run on the small model's out-of-fold predictions (OOF=oof_app_E_stu_tinyvit5m.npy): same budget 60.3%
stuck among the chosen 20% (95% range 56.9-64.0%; DINOv2 60.1%), best simple rule 41.5%, random 28.0%; inside shelters
34.1% vs 17.5% (1.95x); stuck kittens still flagged only 19% of the time; highest flagged/stuck ratio 0.99.

## Bulk import and multi-pet sharing (app only; Dec 16-17 night)
Who posts: in the adoption data 68% of posters list one pet, but posters with 20+ pets (1.5% of posters) list 30% of
pets, so bulk matters for exactly the shelters that need sponsors most.
- CSV in (comma, semicolon or tab; English, Malay or PetFinder column names; ages like "1 tahun 3 bulan") + photos
  matched by a "photos" column, by PetID prefix, or by a unique pet name. Unmatched photos and duplicate names are listed.
- Each pet: every photo checked on the device (same queue as single pets), best non-problem photo kept as the cover,
  dog/cat guessed from photos when missing, listing scored, tips listed; "needs a boost" pets pre-ticked.
- Local test (4 pets, 7 photos, laptop Chrome): 6 s for all. Results CSV download; campaigns start in sheet order.
- Sharing several pets: one group picture (feed 4:5 or story 9:16, up to 6 pets), one caption (English / BM), a ZIP
  with every chosen pet's feed and story cards + captions.txt, or the phone's share sheet (up to 10 files).

## Takeaways
- Photos matter: +0.04 to +0.055 QWK over the best tabular model, on the fair split.
- Model family barely matters (all within ~0.01); keep LightGBM categorical (small, cheap to ship).
- Both photo features need a photo model at run time. CLIP B/32 is ~350 MB; MobileCLIP2-S0 keeps 70-75% of the
  photo gain and ships as a 12 MB ONNX file with essentially no extra loss (RMSE 18.136 vs 18.122).
