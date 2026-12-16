"""Step 24: app/models/labels.json with ONLY the IDs the shipped model can tell apart.

Why: Kaggle rule 4b says we must not publish or redistribute the Competition Data. The full breed list
(307 rows from breed_labels.csv) is a copy of a competition file, so the public app must not ship it.

What the app needs: for each dropdown choice, a number the model understands.
- Breed1/Breed2/State/Color are categorical in LightGBM. A category that never appears in any split
  goes the same way as every other unseen category, so all of them give IDENTICAL predictions.
  We keep only the IDs used in at least one split, plus "Other breed" = 9999 and "Other state" = 99999.
- 9999 is > 0, so mixed_breed (Breed2 > 0) stays right when the second breed is "Other".
- States: all 15 Malaysian states are listed by name (public geography); a state the model never
  splits on gets 99999, which predicts the same as its real ID.
- Breed and colour NAMES are common English words, typed here, not read from the competition files.

tools/js_check/labels_check.mjs proves "Other" == every unused ID on the 206 test pets.
"""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = json.load(open(os.path.join(ROOT, "app", "models", "adoption_lgbm.json")))
feats = M["features"]

used = {k: set() for k in ["Breed1", "Breed2", "State", "Color1", "Color2", "Color3"]}
for t in M["trees"]:
    for n, f in enumerate(t["f"]):
        name = feats[f]
        if name in used:
            assert t["cat"][n] != 0, f"numeric split on categorical {name}"
            used[name].update(int(v) for v in t["cat"][n])
for k, v in used.items():
    print(f"{k}: {len(v)} IDs used")

# public breed names (PetFinder.my listing-form IDs). type 1 = dog, 2 = cat, 0 = both.
BREEDS = {20: (1, "Beagle"), 26: (1, "Belgian Shepherd Malinois"), 39: (1, "Border Collie"), 60: (1, "Chihuahua"),
          69: (1, "Cocker Spaniel"), 75: (1, "Dachshund"), 76: (1, "Dalmatian"), 78: (1, "Doberman Pinscher"),
          103: (1, "German Shepherd Dog"), 109: (1, "Golden Retriever"), 119: (1, "Husky"), 128: (1, "Jack Russell Terrier"),
          141: (1, "Labrador Retriever"), 152: (1, "Miniature Pinscher"), 173: (1, "Pit Bull Terrier"), 178: (1, "Pomeranian"),
          179: (1, "Poodle"), 182: (1, "Pug"), 189: (1, "Rottweiler"), 195: (1, "Schnauzer"), 205: (1, "Shih Tzu"),
          206: (1, "Siberian Husky"), 207: (1, "Silky Terrier"), 213: (1, "Spitz"), 218: (1, "Terrier"),
          241: (2, "Abyssinian"), 243: (2, "American Shorthair"), 247: (2, "Bengal"), 251: (2, "British Shorthair"),
          252: (2, "Burmese"), 254: (2, "Calico"), 264: (2, "Domestic Long Hair"), 265: (2, "Domestic Medium Hair"),
          266: (2, "Domestic Short Hair"), 276: (2, "Maine Coon"), 283: (2, "Oriental Short Hair"), 285: (2, "Persian"),
          289: (2, "Russian Blue"), 292: (2, "Siamese"), 299: (2, "Tabby"), 300: (2, "Tiger"), 303: (2, "Tortoiseshell"),
          306: (2, "Tuxedo"), 307: (0, "Mixed Breed")}
STATES = {41336: "Johor", 41325: "Kedah", 41367: "Kelantan", 41401: "Kuala Lumpur", 41415: "Labuan", 41324: "Melaka",
          41332: "Negeri Sembilan", 41335: "Pahang", 41330: "Perak", 41380: "Perlis", 41327: "Pulau Pinang",
          41345: "Sabah", 41342: "Sarawak", 41326: "Selangor", 41361: "Terengganu"}
COLORS = {1: "Black", 2: "Brown", 3: "Golden", 4: "Yellow", 5: "Cream", 6: "Gray", 7: "White"}

breed_ids = (used["Breed1"] | used["Breed2"]) - {0}
missing = breed_ids - set(BREEDS)
assert not missing, f"name these breed IDs: {sorted(missing)}"
assert used["State"] <= set(STATES), sorted(used["State"] - set(STATES))
assert (used["Color1"] | used["Color2"] | used["Color3"]) - {0} <= set(COLORS)

breeds = [{"id": i, "type": BREEDS[i][0], "name": BREEDS[i][1]} for i in sorted(breed_ids, key=lambda i: BREEDS[i][1])]
breeds.append({"id": 9999, "type": 0, "name": "Other breed"})
states = [{"id": i if i in used["State"] else 99999, "name": n} for i, n in sorted(STATES.items(), key=lambda kv: kv[1])]
states.append({"id": 99999, "name": "Outside Malaysia / not sure"})
labels = {"note": "Only the choices the model can tell apart. Any breed or state not listed predicts exactly like 'Other'. "
                  "IDs follow the public PetFinder.my listing form.",
          "breeds": breeds, "colors": [{"id": i, "name": n} for i, n in COLORS.items()], "states": states,
          "other_breed": 9999, "other_state": 99999}
out = os.path.join(ROOT, "app", "models", "labels.json")
json.dump(labels, open(out, "w"), indent=1)
print(f"wrote {out}: {len(breeds)} breeds, {len(states)} states, {len(COLORS)} colours, {os.path.getsize(out)} bytes")
