# Privacy: what StillHere keeps, and where

Plain version for shelters, rescuers and donors. Last updated 16 Dec 2026.

## Short answer

StillHere has **no server, no account and no database of its own**. The website is a set of files.
Everything you type or upload stays **in the browser on your device**.

## What stays on your device

| What | Where | Who can see it |
|---|---|---|
| Pet photos you add | Analysed in your browser. The cover photo of a pet you raise money for is saved in your browser (IndexedDB). | Only you, on this device |
| Listing details, item lists, receipt photos | Your browser (localStorage) | Only you |
| Gifts you record, donor names, private notes | Your browser (localStorage) | Only you |
| Your DuitNow QR picture, payment link, handle | Your browser | Only you, until you post a card |
| Backup file | A file you download | Whoever you give it to |

## What leaves your device

- **Downloading the app**: your browser downloads the app files and the photo model from the host
  (Cloudflare Pages). Like any website, the host sees your IP address and which files were requested.
  We do not add analytics, cookies, trackers or ads.
- **Pictures and captions you post**: only when *you* download them and post them on social media.
- **Feedback form**: only if you open it and choose to fill it in.

Nothing else is sent anywhere. Photos are never uploaded.

## Donors

- A donor's name appears in a thank-you post **only if the donor agreed**. The app asks the shelter to tick
  "the donor said yes" before it keeps a name.
- Amounts are never shown in public posts.
- Names with links, @handles or long numbers (like phone numbers) are refused.

## Money

StillHere never receives, holds or moves money. Donors pay the shelter directly using the shelter's own
QR code, bank account or payment link. The shelter types each gift into the app afterwards.

## Deleting

Shelter tab, "Delete everything in this browser" removes all pets, gifts, pictures and settings from
this browser. Clearing your browser's site data does the same. Backup files you downloaded are yours to delete.

## Pilot shelters

If you test StillHere with us, we only see what you choose to send us (feedback form answers, screenshots,
or numbers you share). We will not publish your shelter's name, photos or quotes without your written OK
(see the consent form in the pilot kit).
