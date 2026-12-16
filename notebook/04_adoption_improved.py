"""Step 4: improved AdoptionSpeed model. More features, tuned LightGBM, honest cut-point tuning."""
import json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
ROOT = _MAIN + "/data/raw/petfinder-adoption-prediction"
df = pd.read_csv(ROOT + r"\train\train.csv")
y = df["AdoptionSpeed"].values
desc = df["Description"].fillna("")

# ---- sentiment json (provided with the data) ----
def sent(pid):
    p = f"{ROOT}\\train_sentiment\\{pid}.json"
    if not os.path.exists(p):
        return (np.nan, np.nan, np.nan)
    with open(p, encoding="utf8") as f:
        d = json.load(f)
    ds = d.get("documentSentiment", {})
    return (ds.get("score", np.nan), ds.get("magnitude", np.nan), len(d.get("sentences", [])))

s = np.array([sent(p) for p in df["PetID"]])
X = df.drop(columns=["Name", "RescuerID", "Description", "PetID", "AdoptionSpeed"]).copy()
X["sent_score"], X["sent_mag"], X["sent_nsent"] = s[:, 0], s[:, 1], s[:, 2]

# ---- hand-made features ----
X["desc_len"] = desc.str.len()
X["desc_words"] = desc.str.split().str.len()
X["desc_has_digit"] = desc.str.contains(r"\d").astype(int)
X["desc_excl"] = desc.str.count("!")
X["has_name"] = df["Name"].notna().astype(int)
nm = df["Name"].fillna("")
X["name_len"] = nm.str.len()
X["name_generic"] = nm.str.lower().str.contains(r"^(no name|none|unnamed|kitten|puppy|cat|dog)", regex=True).astype(int)
X["rescuer_count"] = df.groupby("RescuerID")["PetID"].transform("count")  # how many listings by same rescuer
X["is_free"] = (df["Fee"] == 0).astype(int)
X["age_years"] = df["Age"] / 12
X["mixed_breed"] = ((df["Breed2"] > 0) | (df["Breed1"] == 307)).astype(int)
X["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
X["photos_per_qty"] = df["PhotoAmt"] / df["Quantity"].clip(lower=1)
X["care_score"] = (df[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(axis=1)
print("features:", X.shape[1])

def kappa(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")

def apply_cuts(p, c):
    return np.digitize(p, np.sort(c))

def fit_cuts(p, t):
    start = [0.5, 1.5, 2.5, 3.5]
    f = lambda c: -kappa(t, apply_cuts(p, c))
    return np.sort(minimize(f, start, method="Nelder-Mead", options={"xatol": 1e-3, "maxiter": 300}).x)

params = dict(n_estimators=700, learning_rate=0.02, num_leaves=24, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
              n_jobs=2, verbose=-1)

from sklearn.model_selection import StratifiedGroupKFold
# Group by rescuer so one rescuer's pets never appear in both train and validation (no leakage)
skf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
oof = np.zeros(len(y))
for k, (tr, va) in enumerate(skf.split(X, y, groups=df["RescuerID"])):
    tf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    svd = TruncatedSVD(40, random_state=0)
    ztr = svd.fit_transform(tf.fit_transform(desc.iloc[tr]))
    zva = svd.transform(tf.transform(desc.iloc[va]))
    Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
    for j in range(40):
        Xtr[f"svd{j}"], Xva[f"svd{j}"] = ztr[:, j], zva[:, j]
    m = lgb.LGBMRegressor(**params).fit(Xtr, y[tr])
    oof[va] = m.predict(Xva)
    print(f"fold {k} done", flush=True)
    if k == 0:
        imp = pd.Series(m.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
        print("top features:\n", imp.head(12).to_string())

rmse = np.sqrt(np.mean((y - oof) ** 2))
plain = np.clip(np.rint(oof), 0, 4).astype(int)
print("\nRMSE %.3f (baseline 1.177, previous 1.046)" % rmse)
print("QWK with plain rounding: %.3f (previous 0.317)" % kappa(y, plain))

# honest cut-point tuning: fit cuts on one half of rows, score on the other half, and swap
rng = np.random.RandomState(0)
half = rng.rand(len(y)) < 0.5
res = []
for a, b in [(half, ~half), (~half, half)]:
    c = fit_cuts(oof[a], y[a])
    res.append(kappa(y[b], apply_cuts(oof[b], c)))
print("QWK with tuned cut-points (honest, split-half): %.3f" % np.mean(res))
c_all = fit_cuts(oof, y)
print("cut-points on all OOF (for the final model):", np.round(c_all, 3))
print("predicted class share:", np.round(np.bincount(apply_cuts(oof, c_all), minlength=5) / len(y), 3))
pd.DataFrame({"oof": oof, "y": y}).to_csv(_MAIN + "/data/adoption_oof.csv", index=False)
