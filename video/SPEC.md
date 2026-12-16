# SPEC: Marginal Paw, Kaggle video v1 (storyline A)

GOAL:    A judge who never heard of us can say: "it finds the pets who will wait longest and helps the shelter
         raise their care money, on a phone, for free, and the numbers are honest."
OUTPUT:  HyperFrames, 1920 x 1080, 30 fps. Kaggle limit: 3:00 or less.
TIME:    160 s x 30 = 4,800 frames. Music to add (target ~80 BPM = 22.5 frames per beat).
LOOK:    The app's own medium, nothing else.
         paper #fbf8f4 (ground), card #ffffff, soft #fff6ec, line #e3ddd4, ink #1d2b36, muted #5b6770,
         accent #e4572e (ONE use per shot: the badge, the number, the name), good #2a7d4f.
         Display: Inter 900, 104 px, tracking -2%. Body: Inter 700 at 44 px; small notes Inter 400 30 px.
         UI: the app's real classes (card radius 14, buttons radius 10, pill badges), drawn at 2x phone scale.
         Shadow under the phone and cards: 0 24 60 rgba(29,43,54,.18). No grain, no vignette.
OBJECTS: Phone: ink body #1d2b36, 16 px bezel, 64 px corner radius, 460 x 940 px, screen = the real app.
         Pet photo: assets/pet.svg (LABELLED PLACEHOLDER until a pilot shelter gives a real pet with consent;
         never a competition photo, never the owner's own cat photos).
         Sponsor card: the app's real 9:16 story card layout (name, facts, "Every gift goes to food, vet care
         and shelter.", QR, "Scan to give").
MOTION:  enter = power3.out 18 f; UI press = back.out(1.6) 9 f scale 0.94->1; type reveal = clip-path wipe
         left->right 14 f; camera push = power2.inOut 40 f; counters = none ease (linear) on the number only.
         One hero move per shot; secondary moves start 4 f later and travel 60%.
SHOTS:   s1 hook      0-10    Milo fills frame, Day counter 1->100. "Some pets wait 100+ days for a home."
         s2 problem  10-24    24 pet tiles; which one first? tiles all look alike; one goes orange at the end.
         s3 name     24-32    the orange tile becomes the phone screen; "Marginal Paw" lands.
         s4 add      32-52    phone: photos drop in, ★ cover picked, "no cat or dog" warning on a wrong photo.
         s5 flag     52-66    "Check this listing" press -> "Needs a boost" badge + tips.
         s6 card     66-86    "Start a sponsor campaign" -> story card EN, flips to BM; the shelter's own DuitNow QR (example QR).
                              (The app does not scan QR codes; captions tell donors to check the payee name.)
         s7 gifts    86-104   gift recorded, progress "12 of 30 days of care", thank-you post (opt-in names, no amounts).
         s8 proof   104-130   10 tiles x 3 rows: random 3, simple rule 4, Marginal Paw 6. Rescuers never seen.
                              Kitten weak spot said openly.
         s9 cost    130-146   RM 0 to run; no server; photos stay on the phone; 26 MB once.
         s10 end    146-160   Milo again; link + repo; tagline EN/BM; hold 3 s.
         (After the pilot: insert a real shelter quote + real numbers between s8 and s9, ~20 s.)
NUMBERS: only from docs/RESULTS.md and README: 60% (95% range 56-64%), random 28%, simple rule 42%,
         1.95x inside one shelter, 41 of 42 non-pet photos caught, kittens: only 18% flagged, 22.6 MB model,
         ~26 MB first visit, RM 0 hosting. Milo's own values (percentile, days, RM) are marked "example".
BANNED:  dark void ground; glow/particles; purple/blue gradients; serif display, italics, mono caps labels;
         everything centred; everything fading/sliding up; text moving while read; three cards in a row;
         KPI grids; logo docked in a corner; the opener "28% of pets wait" (every rival uses it);
         any fake shelter, fake donor name or fake money presented as real.
QA:      t=1 (thumbnail: Milo + counter), 20, 29, 45, 60, 76, 96, 118, 138, 156: each must read as a
         finished poster, text >= 28 px, accent used once.
