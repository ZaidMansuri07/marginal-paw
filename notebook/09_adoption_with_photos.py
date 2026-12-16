"""Step 9: add photo features to the rescuer-grouped AdoptionSpeed models.
Photo features per pet:
  - predicted Pawpularity (ridge trained on the separate Pawpularity data): mean, max, first photo
  - CLIP embedding mean and max across the pet's photos, reduced with PCA fitted on the training fold only
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
sys.path.insert(0, _MAIN + "/notebook")
import adoption_common as ac

DATA = _MAIN + "/data"
THREADS = int(os.environ.get("THREADS", "4"))
K_MEAN, K_MAX = 32, 16

# ---- load per-photo CLIP embeddings and map them to PetID ----
embs, names = [], []
EMB_DIR = os.environ.get("EMB_DIR", "clip_adoption_parts")  # mclip2s0_adoption_parts = small phone model
print("photo embeddings:", EMB_DIR, flush=True)
for p in sorted(glob.glob(DATA + "\\" + EMB_DIR + r"\part_*.npy")):
    embs.append(np.load(p))
    names += open(p[:-4] + ".txt").read().split("\n")
E = np.concatenate(embs)
assert len(E) == len(names), (len(E), len(names))
photo = pd.DataFrame({"PetID": [n.rsplit("-", 1)[0] for n in names],
                      "num": [int(n.rsplit("-", 1)[1].split(".")[0]) for n in names]})
print("photos:", len(E), "| pets with photos:", photo["PetID"].nunique(), flush=True)

# predicted Pawpularity per photo (model fit only on the Pawpularity dataset, so no AdoptionSpeed leakage)
RIDGE = os.environ.get("RIDGE", "pawpularity_ridge.npz")  # pawpularity_ridge_clean.npz = no overlapping photos
print("pawpularity model:", RIDGE, flush=True)
r = np.load(DATA + "\\" + RIDGE)
photo["pawp"] = E @ r["coef"] + r["intercept"]

df, X, desc, y, groups = ac.load()
pet_index = {pid: i for i, pid in enumerate(df["PetID"])}
photo = photo[photo["PetID"].isin(pet_index)].reset_index()

g = photo.groupby("PetID")["pawp"]
pawp = pd.DataFrame({"pawp_mean": g.mean(), "pawp_max": g.max()})
pawp["pawp_first"] = photo[photo["num"] == 1].set_index("PetID")["pawp"]
for c in pawp.columns:
    X[c] = df["PetID"].map(pawp[c]).values

# per-pet mean and max embedding (NaN rows for pets with no photo)
D = E.shape[1]
Emean = np.full((len(df), D), np.nan, dtype=np.float32)
Emax = np.full((len(df), D), np.nan, dtype=np.float32)
rows = photo["PetID"].map(pet_index).values
for pid_row, idx in pd.Series(np.arange(len(photo))).groupby(rows):
    v = E[photo.loc[idx.values, "index"].values]
    Emean[pid_row], Emax[pid_row] = v.mean(0), v.max(0)
has_photo = ~np.isnan(Emean[:, 0])
print("pets with at least one photo: %.1f%%" % (100 * has_photo.mean()), flush=True)


def add_pca(Xtr, Xva, tr, va):
    """PCA fitted on the training fold's pets only, applied to both folds."""
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for M, k, tag in [(Emean, K_MEAN, "pm"), (Emax, K_MAX, "px")]:
        fit_rows = tr[has_photo[tr]]
        pca = PCA(k, random_state=0).fit(M[fit_rows])
        for Xs, ids in [(Xtr, tr), (Xva, va)]:
            Z = np.full((len(ids), k), np.nan)
            ok = has_photo[ids]
            Z[ok] = pca.transform(M[ids[ok]])
            for j in range(k):
                Xs[f"{tag}{j}"] = Z[:, j]
    return Xtr, Xva


MODELS = {
    "lgb_categorical": lambda a, b: lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=24,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
        cat_smooth=20, min_data_per_group=50, n_jobs=THREADS, verbose=-1).fit(a, b, categorical_feature=ac.CAT_COLS),
    "xgboost": lambda a, b: xgb.XGBRegressor(n_estimators=800, learning_rate=0.02, max_depth=5, subsample=0.8,
        colsample_bytree=0.5, min_child_weight=10, reg_lambda=5.0, tree_method="hist", n_jobs=THREADS).fit(a, b),
    "catboost": lambda a, b: CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=6, l2_leaf_reg=5,
        thread_count=THREADS, verbose=0, random_seed=0).fit(a, b, cat_features=ac.CAT_COLS),
}

ONLY = os.environ.get("ONLY")  # e.g. "lgb_categorical" to run one model quickly
if ONLY:
    MODELS = {k: v for k, v in MODELS.items() if k in ONLY.split(",")}
TAG = os.environ.get("TAG", "")

F = ac.folds(X, y, groups)
variants = {"+ pawpularity only": False, "+ pawpularity + CLIP PCA": True}
results = {}
t0 = time.time()
for vname, use_pca in variants.items():
    oofs = {k: np.zeros(len(y)) for k in MODELS}
    for k, (tr, va) in enumerate(F):
        Xtr, Xva = ac.add_text_svd(X.iloc[tr], X.iloc[va], desc.iloc[tr], desc.iloc[va])
        if use_pca:
            Xtr, Xva = add_pca(Xtr, Xva, tr, va)
        for name, fit in MODELS.items():
            oofs[name][va] = fit(Xtr, y[tr]).predict(Xva)
        print(f"[{vname}] fold {k} done  {time.time() - t0:.0f}s", flush=True)
    results[vname] = oofs
    # report and save right away, so a restart cannot lose a finished variant
    print(f"\n--- RESULT {vname} (rescuer-grouped 5-fold; tabular-only best: lgb_cat 0.391, avg-4 0.394)")
    for name, oof in oofs.items():
        ac.report(name, oof, y)
        np.save(f"{DATA}\\oof_photo{TAG}_{'pca' if 'PCA' in vname else 'pawp'}_{name}.npy", oof)
    ac.report("average of the 3", np.mean(list(oofs.values()), axis=0), y)
    print("", flush=True)
