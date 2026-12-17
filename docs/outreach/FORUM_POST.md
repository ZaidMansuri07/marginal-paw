# Draft: competition forum post (optional)

Post in the competition's Discussion tab only after the repository is public and the app is deployed
(both done 16 Dec 2026, so this is ready to post).
Purpose: be open about the pilot, check it is fine with the hosts, and share something useful with others.

---

**Title:** Piloting an open-source shelter tool with a few Malaysian rescuers: any concerns?

Hi everyone,

Our entry, StillHere (earlier name: Marginal Paw), is a free in-browser tool for shelters. It flags pets likely to
wait 100 days or more for a home (trained on the Adoption Prediction data, validated on rescuers it never saw),
suggests the best cover photo, and makes sponsor posts with the shelter's own DuitNow QR and a priced list of what
the money buys. No server: photos and data stay on the device,
and donors pay the shelter directly.

- App: https://stillhere-sheltershub.pages.dev
- Code (Apache-2.0): https://github.com/ZaidMansuri07/stillhere

We would like to invite a few Malaysian shelters and rescuers to try it for two weeks and tell us what works.
How we plan to keep it within the rules:

- The code and app are public, for everyone (rule on private sharing).
- No competition data is shipped or shared. The app contains only trained model weights and summary statistics.
- No requests to the live PetFinder.my site.
- We will not contact organisations connected to the judges.
- Shelters' names, photos or words appear in our writeup only with written consent.

Hosts: please tell us if you would prefer we do this differently. Also happy to share what we learn about
running models in a phone browser (22.6 MB int8 DINOv2, about 1 s per photo on a mid-range Android phone).

---

Notes before posting:
- Check the phone timing is still accurate for the final build, and update the number if not.
- Do not paste any competition data or results tables that include competition rows.
