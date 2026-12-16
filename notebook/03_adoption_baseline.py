"""Step 3: AdoptionSpeed baselines on the Adoption Prediction data (tabular + text), 5-fold CV."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import cohen_kappa_score
import lightgbm as lgb

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
CSV = _MAIN + "/data/raw/petfinder-adoption-prediction/train/train.csv"
df = pd.read_csv(CSV)
y = df["AdoptionSpeed"].values
print("rows:", len(df))
print("label distribution (0=fastest, 4=never adopted):")
print(pd.Series(y).value_counts(normalize=True).sort_index().round(3).to_string())

desc = df["Description"].fillna("")
tab = df.drop(columns=["Name", "RescuerID", "Description", "PetID", "AdoptionSpeed"]).copy()
tab["desc_len"] = desc.str.len()
tab["desc_words"] = desc.str.split().str.len()
tab["has_name"] = df["Name"].notna().astype(int)

def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")

skf = StratifiedKFold(5, shuffle=True, random_state=42)

def run(X, name, text=None):
    oof = np.zeros(len(y))
    for tr, va in skf.split(X, y):
        Xtr, Xva = X.iloc[tr].copy(), X.iloc[va].copy()
        if text is not None:
            tf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
            svd = TruncatedSVD(40, random_state=0)
            ztr = svd.fit_transform(tf.fit_transform(text.iloc[tr]))
            zva = svd.transform(tf.transform(text.iloc[va]))
            for j in range(ztr.shape[1]):
                Xtr[f"svd{j}"], Xva[f"svd{j}"] = ztr[:, j], zva[:, j]
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31,
                              min_child_samples=30, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, n_jobs=2, verbose=-1)
        m.fit(Xtr, y[tr])
        oof[va] = m.predict(Xva)
    rmse = np.sqrt(np.mean((y - oof) ** 2))
    rounded = np.clip(np.rint(oof), 0, 4).astype(int)
    print("%-28s RMSE %.3f | QWK %.3f | exact-acc %.3f" % (name, rmse, qwk(y, rounded), (rounded == y).mean()))
    return oof

print("\nBaselines:")
mean_rmse = np.sqrt(np.mean((y - y.mean()) ** 2))
maj = np.bincount(y).argmax()
print("%-28s RMSE %.3f | QWK %.3f | exact-acc %.3f" % ("always predict mean/majority", mean_rmse, 0.0, (y == maj).mean()))
run(tab, "LightGBM tabular only")
oof = run(tab, "LightGBM tabular + text SVD", text=desc)

print("\nFeature importance is worth a look next; error by class:")
rounded = np.clip(np.rint(oof), 0, 4).astype(int)
print(pd.crosstab(pd.Series(y, name="true"), pd.Series(rounded, name="pred")).to_string())
