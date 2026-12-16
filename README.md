# Marginal Paw

**A free web tool that helps Malaysian shelters and rescuers raise money for the pets who wait longest.**

Entry for the Kaggle hackathon [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good).
Not affiliated with PetFinder.my.

Live app: **https://marginal-paw.pages.dev** (works on a phone; nothing to install, no account).

## What it does for a shelter

1. **Add a pet**: photos and the usual listing details.
   The app picks the photo people are most likely to like as the cover, and warns when a photo shows no cat or dog.
2. **Check the listing**: a model trained on 14,993 past Malaysian listings flags the 20% of pets most likely to
   wait 100+ days for a home ("Needs a boost"), with tips backed by real numbers from past listings.
3. **Start a sponsor campaign** for flagged pets: ready-to-post pictures (Instagram story 9:16, feed 4:5) with the
   shelter's own DuitNow QR printed on them, plus captions in English and Bahasa Malaysia.
4. **Record gifts** that really reached the shelter (QR, bank transfer, e-wallet, cash).
5. **Thank donors**: a thank-you post that names donors only if they agreed, groups them by how often they gave,
   and never shows amounts. Impact numbers ("RM 450 = 112 days of food & care") come only from recorded gifts.
6. **Plan**: a "next 10 months, at least how much?" estimate from 4,000 simulated futures, using the shelter's own
   history once it has two months of gifts.

## How good is it (honest numbers)

All numbers come from rescuers the model never saw during training (rescuer-grouped 5-fold cross-validation).
Details: [docs/RESULTS.md](docs/RESULTS.md).

| Question | Answer |
|---|---|
| If a shelter can sponsor 1 pet in 5, how many of the chosen pets really waited 100+ days? | Model: **60%** (95% range 56-64%). Random pick: 28%. Best simple rule ("adults with few photos"): 42%. |
| Inside one shelter, does it still rank well? | Yes: 34% vs 17.5% by chance (1.95x), 200 rescuers, 5,972 pets. |
| Does it pick the better photo? | Given two photos, it orders them by popularity correctly ~67% of the time (coin flip: 50%). A helpful second opinion, not a judge. |
| Does it notice photos with no pet? | Caught 41 of 42 non-pet test pictures; wrongly warns on 0.5% of real listing photos (it never blocks). |
| Is it fair across groups? | Flag rates follow real waiting rates (max ratio 1.01). It **misses many kittens** who end up waiting: only 18% of them get flagged. |

## Privacy and money

- **No server, no account.** Everything a shelter enters stays in its own browser (localStorage and IndexedDB).
  Photos are analysed on the device and never uploaded.
- **The app never touches money.** Donors pay the shelter directly through its own QR, bank or link; the shelter
  records each gift. In demo mode the give buttons are clearly marked as simulated.
- **Donor names** appear only if the donor agreed. Amounts never appear in public posts.
- **Backups** are one JSON file the shelter downloads and keeps.

## Costs

| Item | Cost |
|---|---|
| Hosting (static files, Cloudflare Pages free plan) | RM 0 |
| AI (runs in the browser) | RM 0, no API key, no per-photo bill |
| First visit | about 26 MB download, cached after that |
| Gifts | whatever the shelter's own bank or gateway charges; for small gifts a DuitNow QR is usually cheapest |

Fee sources and examples: [docs/COSTS.md](docs/COSTS.md) (checked 16 Dec 2026; confirm with your provider).

## Limits

- Trained on 2018 listings from one platform. Patterns may have changed.
- A flag is a ranking of patterns in past listings, not a judgement of the pet and not a promise.
- It misses many young kittens who end up waiting. "No flag" does not mean "safe".
- Data lives in one browser. Clearing the browser or losing the phone loses it unless there is a backup.
- The Bahasa Malaysia text should be checked by a native speaker.

## Run it locally

```bash
python tools/serve_app.py            # app/ at http://127.0.0.1:8770
python tools/build_dist.py           # makes dist/ and checks it (sizes, no data, headers)
python tools/serve_app.py dist 8771  # test the built site
```

The local server sends the same headers as the real host (`app/_headers`): cross-origin isolation for
multi-threaded WebAssembly and a strict content security policy.

## Deploy (Cloudflare Pages, free)

1. `python tools/build_dist.py`
2. Cloudflare dashboard: Workers & Pages, Create, Pages, **Upload assets**, choose the `dist/` folder.
   Or with the CLI: `npx wrangler pages deploy dist --project-name marginal-paw`
3. Open the site and check that "Photo model ready ... (4 threads)" appears after adding a photo.

GitHub Pages is not suitable: it cannot send the cross-origin isolation headers.

## Checks

```bash
node tools/js_check/check.mjs         # browser code = Python reference (needs data/js_check/vectors.json)
node tools/js_check/labels_check.mjs  # short dropdown lists give identical predictions
node tools/js_check/rules_check.mjs   # name filter, gift limits, impact counter, forecast
```

## Rebuild the models

The training data is **not** in this repository (competition rules). With the competition data in `data/raw/`,
run the scripts in `notebook/` in number order (they find the repo root on their own; set `MARGINAL_PAW_ROOT`
to point them somewhere else). Main ones:

| Script | What it makes |
|---|---|
| `16_extract_adoption_open.py` | DINOv2 photo features for every listing photo |
| `18_app_inputs_only.py`, `19_export_app_model.py` | the adoption model, using only what the app asks |
| `17_export_open_onnx.py` | the 22.6 MB int8 photo model (ONNX) |
| `20_pet_check.py` | the "no cat or dog found" check |
| `21_error_analysis.py` | same-budget proof, fairness, biggest misses |
| `22_js_test_vectors.py`, `23_app_support_files.py`, `24_app_labels.py` | test answers and small app files |

## Licences

Code: Apache-2.0 ([LICENSE](LICENSE)). Documentation: CC BY 4.0. Third-party parts: [NOTICE](NOTICE)
(DINOv2 by Meta, Apache-2.0; ONNX Runtime Web, MIT).
