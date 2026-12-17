# Feedback form (to build in Google Forms)

Make it in Google Forms with these questions, set "Collect email addresses" to **off**, then put the form's
public link in `app/pilot.json` as `feedback_url` and rebuild (`python tools/build_dist.py`).
Give the form a bilingual title: "StillHere: pilot feedback / maklum balas".

Keep it to about 3 minutes. Every question except 1 is optional.

| # | Question (EN / BM) | Type |
|---|---|---|
| 1 | Are you a shelter or an individual rescuer? / Anda shelter atau penyelamat individu? | Choice: Shelter, Individual rescuer, Other |
| 2 | About how many animals are in your care? / Lebih kurang berapa ekor haiwan dalam jagaan anda? | Choice: 1-10, 11-50, 51-200, 200+ |
| 3 | How easy was it to add a pet and see the result? / Sejauh mana mudah untuk menambah haiwan dan melihat keputusan? | Scale 1 (very hard) - 5 (very easy) |
| 4 | When the app suggested a cover photo (★), did you agree? / Adakah anda setuju dengan gambar utama yang dicadangkan? | Choice: Mostly yes, Sometimes, Mostly no, Did not see one |
| 5 | Did the pets marked "Likely long wait" match the ones you think wait longest? / Adakah haiwan bertanda "Likely long wait" sama dengan yang anda rasa paling lama menunggu? | Choice: Mostly yes, Some, Mostly no, Not sure |
| 6 | Did you post a sponsor card or caption? Where? / Adakah anda memuat naik kad tajaan atau kapsyen? Di mana? | Checkboxes: Instagram, Facebook, WhatsApp, TikTok, Did not post |
| 7 | If you are happy to share: how many gifts did you record, and the total in RM? / Jika sudi: berapa sumbangan yang direkodkan dan jumlah RM? | Short text |
| 8 | Which part was most useful? / Bahagian mana paling berguna? | Checkboxes: Cover photo pick, "Likely long wait" flag, Story/feed pictures, Priced list of what the money buys, Message to close supporters, News and update posts, Receipt posts, Captions, Gift records, Thank-you post, 10-month estimate, None |
| 9 | What was confusing, broken or missing? / Apa yang mengelirukan, rosak atau tiada? | Paragraph |
| 10 | Would you keep using it after the pilot? Why? / Adakah anda akan terus menggunakannya? Kenapa? | Choice: Yes, Maybe, No + Paragraph |
| 11 | May we quote your answers to 9 and 10 in our public Kaggle report? / Bolehkah kami memetik jawapan 9 dan 10? | Choice: Yes with my shelter's name, Yes without any name, No |

## How we will report it

- Counts only: "4 of 5 pilot users posted at least one card." Never percentages from 5 people.
- Numbers exactly as given, labelled "reported by the shelter".
- No claims that the app caused gifts or adoptions.
