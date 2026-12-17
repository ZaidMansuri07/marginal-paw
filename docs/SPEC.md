# StillHere (earlier name: Marginal Paw): 1-page product spec (first version, Nov 2026)
Draft, Dec 16, 2026. Plain version for us; the writeup will reuse it.

## The problem in one line
Malaysian shelters and rescuers have little money and little time. Some pets wait much longer than others, and
fundraising is mostly ad hoc posts. They need to know **which pets to campaign for**, **how to present them**, and
**how to show donors where the money went**.

## Who uses it
| Person | What they want | What they do in the app |
|---|---|---|
| Shelter worker / rescuer (main user) | Fill the sponsorship budget, get pets adopted | Add a pet, get checks and tips, start a "sponsor this pet" campaign, post thank-yous |
| Donor | Give a little, see that it mattered | Open a pet's campaign link, pick a small item ("RM 8 = 3 days of kibble"), tip |
| Pet owner (Premium Feature) | Fun, a nice photo card | Pick their best pet photo, unlock a shareable card with a small tip to a shelter pet |
| PetFinder.my | More adoptions and funds across the platform | Could plug the same models into its listing page (no server cost: runs in the browser) |

## What the app does (MVP)
1. **Add a pet (shelter):** upload photos and the usual listing fields.
   - Photo check: "we could not see a cat or dog in this photo, use it anyway?" (never blocks).
   - Pre-fills Dog/Cat when the photo model is sure.
   - **Best cover photo:** ranks the shelter's own photos by predicted appeal.
   - **"Needs extra help" flag:** this pet is in the top 20% most likely to stay unadopted for 100+ days.
     Shown as a ranking, never as a verdict on the pet.
   - Listing tips only where our data backs them (checked in the error analysis, not guessed).
2. **Sponsor campaign page (donor):** pet card, small concrete items, progress bar toward a small goal, tip button.
   Payment is **simulated** in the demo and labelled so. Optional, opt-in name for the thank-you post.
3. **Shelter dashboard:**
   - Impact counter from REAL entries only (money in, days of care funded at the shelter's own cost per day,
     sponsored pets marked adopted), with CSV export to share with PetFinder.my.
   - "Next 10 months, at least" forecast: stuck-pet count from the model x the shelter's own care cost, and money
     raised as a simulation over visible assumptions ("at least RM X in 9 of 10 simulated futures").
   - Weekly/monthly thank-you post image: tiers, never amounts; made in the browser.

## How money moves
Donor -> the shelter's OWN payment method (its existing bank / DuitNow QR / fundraising page). We never hold money.
In the demo, payment is a sandbox and is said to be one. Small gifts are pooled into monthly tiers (e.g. "Kibble
Club") so card fees on tiny gifts do not eat them. Fallback rule: if a pet's goal is met or the pet is adopted,
extra money goes to the next pet's care.

## ML under the hood (all validated on pets and photos the model never saw)
| Part | Input | Output | Honest number |
|---|---|---|---|
| Photo model DINOv2-small, int8, 22.6 MB, runs in the browser | 1 photo | 768 numbers | phone: 1.1 s per photo (0.4 s with WebGPU) |
| Photo appeal (ridge) | those numbers | score 1-100, used to RANK photos | picks the more popular of 2 photos 67% of the time (coin: 50%) |
| Stuck-pet ranking (LightGBM, 124 inputs, JSON) | listing fields + text + photos | risk of a 100+ day wait | top-20% flagged really stuck 60% (chance 28%) |
| Pet check (ImageNet layer, 0.78 MB) | same 768 numbers | pet / no pet, dog / cat | catches 98% of non-pet images, flags 0.5% of real listing photos |

## Safety and trust (in the MVP, not "later")
- Donor names opt-in only; never show amounts; name filter; donor data stays in the shelter's browser.
- Rate limit and "suspicious spike" flag on tips; no fake activity feed (demo data labelled "demo").
- Predictions are rankings and correlations ("pets like Milo often wait longer"), never causes or promises.
- Pet check never blocks a shelter's photo; the user always decides.

## What is simulated (say it plainly in the writeup)
Payments, PetFinder.my integration, "boost to top of the adoption page", and any sample donors in the demo.

## Not doing
Exact adoption-day predictions as the product; scraping or calling the live PetFinder.my; storing donor data on a
server; shipping competition photos in the demo; physical goods.

## Cost
Static hosting plus browser-side models: $0 inference. First visit downloads ~24 MB (cached after), loaded only
when the user adds a photo. Cost per 1,000 users to be measured in Phase 5 and set against the forecast.

## Done means
A judge on a phone can add a NEW pet photo, see the check, cover pick and "needs help" flag in a few seconds,
make a pretend donation, and watch the impact counter and thank-you post update.
