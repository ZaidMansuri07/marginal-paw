"""Step 22: test cases for the JavaScript port (app/js/scorer.js), checked by tools/js_check/check.mjs.

Reference answers come from the TRAINING code paths, not from a copy of the JS logic:
  - listing numbers: adoption_common.load() formulas (re-run here on raw rows; asserted equal on all real pets)
  - text: sklearn's own TfidfVectorizer tokeniser with the exported vocabulary + idf, then the exported SVD
  - photos: adoption_common.photo_features() for real pets; exported ridge + PCA
  - trees: the JSON tree walker that step 19 verified against LightGBM (max diff 2e-8)
  - pet check: step 20 rule with the shipped int8 pet_head.bin
Writes data/js_check/vectors.json (competition-derived, stays in data/, never shipped)."""
import os, sys, json, math, glob
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
EMB = os.environ.get("BACKBONE", "dinov2_s")  # stu_<tag> = the distilled small photo model (steps 28, 31)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adoption_common as ac

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
DATA = _MAIN + "/data"
M = _MAIN + "/app/models"
N = int(os.environ.get("N", 200))
J = {k: json.load(open(f"{M}\\{k}.json")) for k in ["adoption_lgbm", "text_svd", "photo_heads", "adoption_meta", "pet_head"]}
FEATS = J["adoption_lgbm"]["features"]
RAW = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength", "Vaccinated",
       "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]


def derive(d):
    """adoption_common.load() formulas on raw rows (asserted equal below)."""
    desc = d["Description"].fillna("")
    X = d[RAW].astype(float).copy()
    X["desc_len"] = desc.str.len()
    X["desc_words"] = desc.str.split().str.len()
    X["desc_has_digit"] = desc.str.contains(r"\d").astype(int)
    X["desc_excl"] = desc.str.count("!")
    nm = d["Name"].fillna("")
    X["has_name"] = d["Name"].notna().astype(int)
    X["name_len"] = nm.str.len()
    X["name_generic"] = nm.str.lower().str.match(r"(?:no name|none|unnamed|kitten|puppy|cat|dog)").astype(int)
    X["is_free"] = (d["Fee"] == 0).astype(int)
    X["age_years"] = d["Age"] / 12
    X["mixed_breed"] = ((d["Breed2"] > 0) | (d["Breed1"] == 307)).astype(int)
    X["n_colors"] = (d[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    X["photos_per_qty"] = d["PhotoAmt"] / d["Quantity"].clip(lower=1)
    X["care_score"] = (d[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(axis=1)
    X["sent_local_nsent"] = ac.local_sentence_count(desc).values
    return X


df, X, desc, y, groups = ac.load()
Xd = derive(df)
for c in Xd.columns:
    if c in X:
        a, b = Xd[c].values.astype(float), X[c].values.astype(float)
        assert np.allclose(a, b, equal_nan=True), c
print("derive() == adoption_common.load() on all", len(df), "pets")

T = J["text_svd"]
tf = TfidfVectorizer(vocabulary=T["vocabulary"], ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
tf.fit(["placeholder"]); tf.idf_ = np.array(T["idf"])
SV = np.array(T["components"])
svd = lambda docs: tf.transform(docs) @ SV.T

P = J["photo_heads"]
coef, icpt = np.array(P["pawpularity_ridge"]["coef"]), P["pawpularity_ridge"]["intercept"]
pmM, pmC = np.array(P["pca_mean_emb"]["mean"]), np.array(P["pca_mean_emb"]["components"])
pxM, pxC = np.array(P["pca_max_emb"]["mean"]), np.array(P["pca_max_emb"]["components"])


def tree_predict(row):  # copied unchanged from step 19 (verified vs LightGBM)
    s = 0.0
    for t in J["adoption_lgbm"]["trees"]:
        n = t["root"]
        while n >= 0:
            x = row[t["f"][n]]
            if t["cat"][n] != 0:
                go_left = (not math.isnan(x)) and x >= 0 and int(x) in t["cat"][n]
            else:
                mt = t["mt"][n]
                if math.isnan(x) and mt != 2:
                    x = 0.0
                go_left = bool(t["dl"][n]) if (mt == 1 and x == 0.0) or (mt == 2 and math.isnan(x)) else x <= t["t"][n]
            n = t["l"][n] if go_left else t["r"][n]
        s += t["leaves"][-n - 1]
    return s


# per-photo embeddings in photo-number order
names, embs = [], []
for f in sorted(glob.glob(DATA + "\\" + EMB + r"_adoption_parts\part_*.npy")):
    embs.append(np.load(f)); names += open(f[:-4] + ".txt").read().split()
E = np.concatenate(embs)
by_pet = {}
for i, nm in enumerate(names):
    pid, num = nm.rsplit("-", 1)
    by_pet.setdefault(pid, []).append((int(num.split(".")[0]), i))
pawp_ref, Emean, Emax, has_photo = ac.photo_features(df, f"{EMB}_adoption_parts", f"{EMB}_ridge_clean.npz")

rng = np.random.RandomState(7)
pick = list(rng.choice(len(df), N, replace=False))
pets = df.iloc[pick].copy()
pets["case"] = "real pet"
# made-up edge cases built from real rows
base = df.iloc[pick[:6]].copy()
edits = [("no name, empty description", dict(Name=np.nan, Description=np.nan)),
         ("Malay + Chinese + emoji", dict(Description="Kucing comel 很可爱的猫咪!! Sangat manja 😺. Vaccinated 2x, dewormed... Call 012-3456789?")),
         ("accents, combining marks, underscores", dict(Name="Café", Description="cafe\u0301 naïve résumé a1 x_y __ é. Ok! ok? OK")),
         ("generic name, only spaces", dict(Name="Puppy 3", Description="   \t  \n ")),
         ("no photos", dict(PhotoAmt=0)),
         ("group listing, high fee, odd breed", dict(Quantity=5, Fee=1500, Breed1=999, Breed2=264, State=99999))]
for (label, ch), (_, row) in zip(edits, base.iterrows()):
    r = row.copy()
    for k, v in ch.items():
        r[k] = v
    r["case"] = label
    pets = pd.concat([pets, r.to_frame().T])
pets = pets.reset_index(drop=True)
for c in RAW:
    pets[c] = pets[c].astype(float)

Xp = derive(pets)
S = svd(pets["Description"].fillna("").tolist())
cases = []
for i, r in pets.iterrows():
    pid = r["PetID"]
    photos = [] if r["PhotoAmt"] == 0 else [E[j] for _, j in sorted(by_pet.get(pid, []))]
    f = {c: float(Xp.loc[i, c]) for c in Xp.columns}
    for k in range(SV.shape[0]):
        f[f"svd{k}"] = float(S[i, k])
    if photos:
        Pm = np.array(photos, dtype=np.float64)  # exact math reference (JS works in float64)
        sc = Pm @ coef + icpt
        f.update(pawp_mean=float(sc.mean()), pawp_max=float(sc.max()), pawp_first=float(sc[0]))
        for j, v in enumerate((Pm.mean(0) - pmM) @ pmC.T): f[f"pm{j}"] = float(v)
        for j, v in enumerate((Pm.max(0) - pxM) @ pxC.T): f[f"px{j}"] = float(v)
        if r["case"] == "real pet":  # photo features must equal the training pipeline's
            k = df.index[df.PetID == pid][0]
            assert abs(f["pawp_mean"] - pawp_ref.pawp_mean[k]) < 1e-4 and abs(f["pawp_first"] - pawp_ref.pawp_first[k]) < 1e-4, pid
    else:
        for c in FEATS:
            if c.startswith(("pawp_", "pm", "px")): f[c] = float("nan")
    row = [f[c] for c in FEATS]
    raw = tree_predict(row)
    pet = {c: (None if (isinstance(r[c], float) and math.isnan(r[c])) else r[c]) for c in RAW + ["Name", "Description"]}
    cases.append({"case": r["case"], "pet": pet, "photos": [p.tolist() for p in photos],
                  "features": [None if math.isnan(v) else v for v in row], "raw": raw,
                  "cls": int(np.digitize(raw, np.sort(J["adoption_meta"]["cutpoints"])))})

# pet check reference on 300 photos (int8 head exactly as shipped)
raw_bin = open(M + r"\pet_head.bin", "rb").read()
Wq = np.frombuffer(raw_bin[:768000], np.int8).reshape(1000, 768).astype(np.float64)
sc8 = np.frombuffer(raw_bin[768000:772000], "<f4").astype(np.float64); b8 = np.frombuffer(raw_bin[772000:], "<f4").astype(np.float64)
PH = J["pet_head"]
sel = np.random.RandomState(3).choice(len(E), 300, replace=False)
pc = []
for j in sel:
    z = (Wq @ E[j].astype(np.float64)) * sc8 + b8
    bd, bc = z[PH["dog_classes"]].max(), z[PH["cat_classes"]].max()
    rank = int((z > max(bd, bc)).sum()); gap = bd - bc
    pc.append({"emb": E[j].tolist(), "rank": rank, "looksLikePet": rank < PH["top_k"],
               "kind": ("dog" if gap >= 0 else "cat") if abs(gap) >= PH["sure_gap"] else "unsure", "gap": float(gap)})

os.makedirs(DATA + r"\js_check", exist_ok=True)
json.dump({"features": FEATS, "cases": cases, "pet_check": pc}, open(DATA + r"\js_check\vectors.json", "w"))
print(f"wrote {len(cases)} pet cases ({sum(c['case'] != 'real pet' for c in cases)} made-up edge cases) + {len(pc)} pet-check photos")
