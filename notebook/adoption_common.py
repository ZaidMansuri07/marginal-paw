"""Shared code for the AdoptionSpeed experiments: features, grouped folds, text SVD, cut-point tuning."""
import json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import cohen_kappa_score

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
ROOT = _MAIN + "/data/raw/petfinder-adoption-prediction"
CAT_COLS = ["Breed1", "Breed2", "State", "Color1", "Color2", "Color3"]


def _sentiment(pid):
    p = f"{ROOT}\\train_sentiment\\{pid}.json"
    if not os.path.exists(p):
        return (np.nan, np.nan, np.nan)
    with open(p, encoding="utf8") as f:
        d = json.load(f)
    ds = d.get("documentSentiment", {})
    return (ds.get("score", np.nan), ds.get("magnitude", np.nan), len(d.get("sentences", [])))


def load():
    """Returns df, X (tabular features), desc (text), y, groups (RescuerID)."""
    df = pd.read_csv(ROOT + r"\train\train.csv")
    y = df["AdoptionSpeed"].values
    desc = df["Description"].fillna("")
    s = np.array([_sentiment(p) for p in df["PetID"]])
    X = df.drop(columns=["Name", "RescuerID", "Description", "PetID", "AdoptionSpeed"]).copy()
    X["sent_score"], X["sent_mag"], X["sent_nsent"] = s[:, 0], s[:, 1], s[:, 2]
    X["desc_len"] = desc.str.len()
    X["desc_words"] = desc.str.split().str.len()
    X["desc_has_digit"] = desc.str.contains(r"\d").astype(int)
    X["desc_excl"] = desc.str.count("!")
    nm = df["Name"].fillna("")
    X["has_name"] = df["Name"].notna().astype(int)
    X["name_len"] = nm.str.len()
    X["name_generic"] = nm.str.lower().str.match(r"(?:no name|none|unnamed|kitten|puppy|cat|dog)").astype(int)
    X["rescuer_count"] = df.groupby("RescuerID")["PetID"].transform("count")
    X["is_free"] = (df["Fee"] == 0).astype(int)
    X["age_years"] = df["Age"] / 12
    X["mixed_breed"] = ((df["Breed2"] > 0) | (df["Breed1"] == 307)).astype(int)
    X["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    X["photos_per_qty"] = df["PhotoAmt"] / df["Quantity"].clip(lower=1)
    X["care_score"] = (df[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(axis=1)
    return df, X, desc, y, df["RescuerID"].values


def folds(X, y, groups, n=5, seed=42):
    """Rescuer-grouped, label-stratified folds: one rescuer's pets never span train and validation."""
    return list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(X, y, groups=groups))


def add_text_svd(Xtr, Xva, dtr, dva, k=40, max_features=20000, return_models=False):
    """TF-IDF + SVD fitted on the training fold only."""
    tf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    svd = TruncatedSVD(k, random_state=0)
    ztr = svd.fit_transform(tf.fit_transform(dtr))
    zva = svd.transform(tf.transform(dva))
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for j in range(k):
        Xtr[f"svd{j}"], Xva[f"svd{j}"] = ztr[:, j], zva[:, j]
    return (Xtr, Xva, tf, svd) if return_models else (Xtr, Xva)


def photo_features(df, emb_dir, ridge_file, data=_MAIN + "/data"):
    """Per-pet photo features (same as step 09): predicted Pawpularity mean/max/first-photo, plus per-pet mean and
    max embeddings (NaN rows for pets without photos). Returns (pawp DataFrame aligned to df, Emean, Emax, has_photo)."""
    import glob
    embs, names = [], []
    for p in sorted(glob.glob(data + "\\" + emb_dir + r"\part_*.npy")):
        if p.endswith(".tmp.npy"):
            continue
        embs.append(np.load(p))
        names += open(p[:-4] + ".txt").read().split("\n")
    E = np.concatenate(embs)
    photo = pd.DataFrame({"PetID": [n.rsplit("-", 1)[0] for n in names],
                          "num": [int(n.rsplit("-", 1)[1].split(".")[0]) for n in names]})
    r = np.load(data + "\\" + ridge_file)
    photo["pawp"] = E @ r["coef"] + r["intercept"]
    pet_index = {pid: i for i, pid in enumerate(df["PetID"])}
    photo = photo[photo["PetID"].isin(pet_index)].reset_index()
    g = photo.groupby("PetID")["pawp"]
    pawp = pd.DataFrame({"pawp_mean": g.mean(), "pawp_max": g.max()})
    pawp["pawp_first"] = photo[photo["num"] == 1].set_index("PetID")["pawp"]
    pawp = pawp.reindex(df["PetID"]).reset_index(drop=True)
    D = E.shape[1]
    Emean = np.full((len(df), D), np.nan, dtype=np.float32)
    Emax = np.full((len(df), D), np.nan, dtype=np.float32)
    rows = photo["PetID"].map(pet_index).values
    for pid_row, idx in pd.Series(np.arange(len(photo))).groupby(rows):
        v = E[photo.loc[idx.values, "index"].values]
        Emean[pid_row], Emax[pid_row] = v.mean(0), v.max(0)
    return pawp, Emean, Emax, ~np.isnan(Emean[:, 0])


def local_sentence_count(desc):
    """Free stand-in for the Google NL API sentence count: split on . ! ? (works in the browser too)."""
    return desc.str.split(r"[.!?]+").apply(lambda parts: sum(1 for s in parts if s.strip()))


def kappa(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")


def apply_cuts(p, c):
    return np.digitize(p, np.sort(c))


def fit_cuts(p, t):
    f = lambda c: -kappa(t, apply_cuts(p, c))
    return np.sort(minimize(f, [0.5, 1.5, 2.5, 3.5], method="Nelder-Mead",
                            options={"xatol": 1e-3, "maxiter": 300}).x)


def honest_qwk(oof, y, seed=0):
    """Tune cut-points on one random half, score on the other half, swap, average."""
    half = np.random.RandomState(seed).rand(len(y)) < 0.5
    res = [kappa(y[b], apply_cuts(oof[b], fit_cuts(oof[a], y[a]))) for a, b in [(half, ~half), (~half, half)]]
    return float(np.mean(res))


def report(name, oof, y):
    rmse = np.sqrt(np.mean((y - oof) ** 2))
    plain = kappa(y, np.clip(np.rint(oof), 0, 4).astype(int))
    print(f"{name:<34} RMSE {rmse:.3f} | QWK plain {plain:.3f} | QWK tuned {honest_qwk(oof, y):.3f}", flush=True)
