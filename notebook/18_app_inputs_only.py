"""Step 18: fix train-serve skew. The live app cannot get:
  - Google Cloud Natural Language sentiment (score, magnitude, sentence count): a paid API
  - rescuer_count: pets per rescuer counted inside this 15k-listing snapshot (a new user has no such history)
  - a 20,000-term TF-IDF vocabulary is heavy to ship to a phone
Remove them one at a time (same rescuer-grouped folds, DINOv2 photo features, LightGBM categorical) and report
the honest score of a model that uses ONLY what a person can type or upload in the app."""
import os, sys, time
import numpy as np
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adoption_common as ac

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
DATA = _MAIN + "/data"
THREADS = int(os.environ.get("THREADS", 6))
K_MEAN, K_MAX = 32, 16

df, X, desc, y, groups = ac.load()
EMB = os.environ.get("BACKBONE", "dinov2_s")  # stu_<tag> = a distilled small model (step 31)
pawp, Emean, Emax, has_photo = ac.photo_features(df, f"{EMB}_adoption_parts", f"{EMB}_ridge_clean.npz")
for c in pawp.columns:
    X[c] = pawp[c].values
X["sent_local_nsent"] = ac.local_sentence_count(desc).values
F = ac.folds(X, y, groups)


def add_pca(Xtr, Xva, tr, va):
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for M, k, tag in [(Emean, K_MEAN, "pm"), (Emax, K_MAX, "px")]:
        pca = PCA(k, random_state=0).fit(M[tr[has_photo[tr]]])
        for Xs, ids in [(Xtr, tr), (Xva, va)]:
            Z = np.full((len(ids), k), np.nan)
            ok = has_photo[ids]
            Z[ok] = pca.transform(M[ids[ok]])
            for j in range(k):
                Xs[f"{tag}{j}"] = Z[:, j]
    return Xtr, Xva


def fit_lgb(a, b):
    return lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=24, min_child_samples=40, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, cat_smooth=20, min_data_per_group=50,
                             n_jobs=THREADS, verbose=-1).fit(a, b, categorical_feature=ac.CAT_COLS)


GOOGLE = ["sent_score", "sent_mag", "sent_nsent"]
VARIANTS = {
    "A  all inputs (as before)":                     dict(drop=["sent_local_nsent"], vocab=20000),
    "B  no Google sentiment (+ free sentence count)": dict(drop=GOOGLE, vocab=20000),
    "C  B + no rescuer_count":                        dict(drop=GOOGLE + ["rescuer_count"], vocab=20000),
    "D  C + text vocab 5,000":                        dict(drop=GOOGLE + ["rescuer_count"], vocab=5000),
    "E  C + text vocab 2,000":                        dict(drop=GOOGLE + ["rescuer_count"], vocab=2000),
}
stuck = (y == 4).astype(int)
k20 = int(0.2 * len(y))
t0 = time.time()
print(f"{'variant':<48} {'RMSE':>6} {'QWK':>6} {'stuck AUC':>10} {'top-20% stuck':>14}", flush=True)
ONLY = os.environ.get("ONLY")  # e.g. "A,D,E" to run some variants only
for name, v in VARIANTS.items():
    if ONLY and name[0] not in ONLY.split(","): continue
    Xv = X.drop(columns=v["drop"])
    oof = np.zeros(len(y))
    for tr, va in F:
        Xtr, Xva = ac.add_text_svd(Xv.iloc[tr], Xv.iloc[va], desc.iloc[tr], desc.iloc[va], max_features=v["vocab"])
        Xtr, Xva = add_pca(Xtr, Xva, tr, va)
        oof[va] = fit_lgb(Xtr, y[tr]).predict(Xva)
    np.save(f"{DATA}\\oof_app_{name[0]}" + ("" if EMB == "dinov2_s" else "_" + EMB) + ".npy", oof)  # never overwrite the shipped OOFs
    rmse = np.sqrt(np.mean((y - oof) ** 2))
    print(f"{name:<48} {rmse:>6.3f} {ac.honest_qwk(oof, y):>6.3f} {roc_auc_score(stuck, oof):>10.3f} "
          f"{stuck[np.argsort(-oof)[:k20]].mean():>14.1%}   ({time.time() - t0:.0f}s)", flush=True)
print("(chance: AUC 0.500, top-20% stuck 28.0%; no-photo tabular model with all inputs: QWK 0.391)")
