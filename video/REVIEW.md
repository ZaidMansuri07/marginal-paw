# Review: video v1 (16 Dec 2026)

Checked with `hyperframes check` (0 errors) and still frames at 1, 6.6, 20, 29, 45, 46, 60, 76, 96, 118, 138, 140, 156, 157 s.

## What works
- One pet (Milo) carries the film from the first frame to the last; each phone step hands off to the next.
- Every number on screen comes from README / RESULTS / app/models/calibration.json. Milo's own values are marked "example".
- Accent used once per shot (the key words, Milo's badge, our row in the proof, the "0").
- The honest parts are in: tested on rescuers it never saw, 95% range, kitten weak spot, demo QR is an example.

## Still to do (in order)
1. **Real pet photo** (with written consent from a pilot shelter): replace assets/pet.svg and pet-2.svg.
   Never use competition photos or the owner's own cat photos.
2. **Sound**: no music yet (`film_silent`). Add a calm bed (~80 BPM) and soft taps on the button presses.
3. **Voice-over** (a real human voice, slow, subtitles on). The voice then sets the timing of each line;
   re-time the scenes to it.
4. **Pilot section** (~20 s, between the proof and the cost scenes): a real shelter quote and real numbers only.
5. **Bahasa Malaysia**: card text and the closing line need a native speaker's check.
6. Small text inside the phone screens (20-24 px) is screen texture; the big lines beside the phone carry the
   meaning. If a judge watches on a phone, consider zooming into the phone at each key step.
7. One still stretch of about 3 s remains (reading hold). Fine once the voice-over drives the timing.

## Claims removed on purpose
- Payee name: the app does NOT scan or verify QR codes. What it does: every caption tells donors "Before you pay,
  check that the name on the payment screen is <shelter>", and the shelter is told to test-scan its card.
  Say exactly that; never say the app "checks" or "stops" a fake QR.
- No cost per 1,000 users on screen yet: docs/COSTS.md does not have that table. Build it first.
