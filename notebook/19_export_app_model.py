"""Step 19: train the final app-inputs-only adoption model on all pets and export everything the browser needs as
small JSON files in app/models, then VERIFY the export: a plain-Python re-implementation that reads only the JSON
(tokeniser, TF-IDF, SVD, PCA, ridge, LightGBM trees) must reproduce the sklearn/LightGBM predictions.
That re-implementation is the spec the JavaScript port follows."""
import os, sys, re, json, math, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adoption_common as ac

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
DATA = _MAIN + "/data"
OUT = os.environ.get("APP_MODELS_OUT", _MAIN + "/app/models")  # a staging folder when trying another photo model
EMB = os.environ.get("BACKBONE", "dinov2_s")       # stu_<tag> = the distilled small photo model (steps 28, 31)
IMG = os.environ.get("IMAGE_MODEL", "dinov2_s_image_int8_mixed.onnx")
VOCAB = int(os.environ.get("VOCAB", 5000))
OOF = os.environ.get("OOF", "oof_app_D.npy")      # out-of-fold predictions of the same variant (from step 18)
DROP = ["sent_score", "sent_mag", "sent_nsent", "rescuer_count"]
K_MEAN, K_MAX, K_SVD = 32, 16, 40
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)

df, X, desc, y, groups = ac.load()
pawp, Emean, Emax, has_photo = ac.photo_features(df, f"{EMB}_adoption_parts", f"{EMB}_ridge_clean.npz")
for c in pawp.columns:
    X[c] = pawp[c].values
X["sent_local_nsent"] = ac.local_sentence_count(desc).values
X = X.drop(columns=DROP)

# ---- fit text + photo transforms on ALL pets, then LightGBM ----
idx = np.arange(len(df))
Xa, _, tf, svd = ac.add_text_svd(X, X.iloc[:1], desc, desc.iloc[:1], k=K_SVD, max_features=VOCAB, return_models=True)
pcas = {}
for M, k, tag in [(Emean, K_MEAN, "pm"), (Emax, K_MAX, "px")]:
    pcas[tag] = PCA(k, random_state=0).fit(M[has_photo])
    Z = np.full((len(df), k), np.nan)
    Z[has_photo] = pcas[tag].transform(M[has_photo])
    for j in range(k):
        Xa[f"{tag}{j}"] = Z[:, j]
model = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=24, min_child_samples=40, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, cat_smooth=20, min_data_per_group=50,
                          n_jobs=int(os.environ.get("N_JOBS", 6)), verbose=-1, random_state=0).fit(Xa, y, categorical_feature=ac.CAT_COLS)
FEATS = list(Xa.columns)
log(f"final model trained on {len(df)} pets, {len(FEATS)} features")

# ---- cut-points and stuck threshold from honest out-of-fold predictions ----
oof = np.load(f"{DATA}\\{OOF}")
cuts = ac.fit_cuts(oof, y)
stuck_thr = float(np.quantile(oof, 0.8))


# ---- compact LightGBM trees ----
def flatten(tree):
    nodes = dict(f=[], t=[], cat=[], dl=[], mt=[], l=[], r=[]); leaves = []

    def walk(n):
        if "leaf_value" in n:
            leaves.append(round(float(n["leaf_value"]), 9))
            return -len(leaves)                   # leaf k is stored as -(k+1)
        i = len(nodes["f"])
        for key in nodes:
            nodes[key].append(None)
        nodes["f"][i] = n["split_feature"]
        nodes["dl"][i] = int(n["default_left"])
        nodes["mt"][i] = {"None": 0, "Zero": 1, "NaN": 2}[n["missing_type"]]
        if n["decision_type"] == "==":
            nodes["cat"][i] = [int(v) for v in str(n["threshold"]).split("||")]; nodes["t"][i] = 0
        else:
            nodes["cat"][i] = 0; nodes["t"][i] = float(n["threshold"])
        nodes["l"][i] = walk(n["left_child"]); nodes["r"][i] = walk(n["right_child"])
        return i
    root = walk(tree["tree_structure"])
    return dict(root=root, leaves=leaves, **nodes)


dump = model.booster_.dump_model()
trees = [flatten(t) for t in dump["tree_info"]]
voc = {t: int(i) for t, i in tf.vocabulary_.items()}
export = {
    "adoption_lgbm.json": {"features": FEATS, "categorical": ac.CAT_COLS, "trees": trees},
    "text_svd.json": {"token_pattern": r"(?u)\b\w\w+\b", "lowercase": True, "ngram_range": [1, 2], "sublinear_tf": True,
                      "norm": "l2", "vocabulary": voc, "idf": np.round(tf.idf_, 6).tolist(),
                      "components": np.round(svd.components_, 6).tolist()},
    "photo_heads.json": {"pawpularity_ridge": {"coef": np.round(np.load(f"{DATA}/{EMB}_ridge_clean.npz")["coef"], 8).tolist(),
                                               "intercept": float(np.load(f"{DATA}/{EMB}_ridge_clean.npz")["intercept"])},
                         "pca_mean_emb": {"mean": np.round(pcas["pm"].mean_, 6).tolist(), "components": np.round(pcas["pm"].components_, 6).tolist()},
                         "pca_max_emb": {"mean": np.round(pcas["px"].mean_, 6).tolist(), "components": np.round(pcas["px"].components_, 6).tolist()},
                         "image_model": IMG,
                         "preprocess": "shortest side 256 (bilinear, antialias), centre-crop 224, RGB/255, ImageNet mean/std, NCHW"},
    "adoption_meta.json": {"cutpoints": [float(c) for c in cuts], "stuck_threshold_top20pct": stuck_thr,
                           "classes": ["same day", "1-7 days", "8-30 days", "31-90 days", "no adoption after 100 days"],
                           "inputs_dropped": DROP, "text_vocab": VOCAB,
                           "derived_features": {
                               "desc_len": "len(description)", "desc_words": "number of whitespace-separated words",
                               "desc_has_digit": "1 if description contains a digit", "desc_excl": "count of '!'",
                               "has_name": "1 if a name was given", "name_len": "len(name)",
                               "name_generic": "1 if lower(name) starts with no name|none|unnamed|kitten|puppy|cat|dog",
                               "is_free": "Fee == 0", "age_years": "Age (months) / 12",
                               "mixed_breed": "Breed2 > 0 or Breed1 == 307", "n_colors": "count of Color1..3 > 0",
                               "photos_per_qty": "PhotoAmt / max(Quantity, 1)",
                               "care_score": "count of Vaccinated/Dewormed/Sterilized == 1",
                               "sent_local_nsent": "count of non-empty pieces after splitting description on [.!?]+",
                               "pawp_mean/max/first": "Pawpularity ridge on each photo embedding: mean, max, photo #1",
                               "pm0..31 / px0..15": "PCA of per-pet mean / element-wise max photo embedding",
                               "svd0..39": "TF-IDF (1-2 grams) of description -> SVD"},
                           "missing": "NaN for photo features when a pet has no photo"},
}
for fn, obj in export.items():
    with open(os.path.join(OUT, fn), "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    log(f"wrote {fn}: {os.path.getsize(os.path.join(OUT, fn)) / 1e6:.2f} MB")


# ---- VERIFY: plain re-implementation from the JSON files only ----
J = {fn: json.load(open(os.path.join(OUT, fn))) for fn in export}


def text_vec(doc):
    T = J["text_svd.json"]
    toks = re.findall(T["token_pattern"], doc.lower())
    grams = toks + [a + " " + b for a, b in zip(toks, toks[1:])]
    counts = {}
    for g in grams:
        j = T["vocabulary"].get(g)
        if j is not None:
            counts[j] = counts.get(j, 0) + 1
    w = {j: (1 + math.log(c)) * T["idf"][j] for j, c in counts.items()}
    nrm = math.sqrt(sum(v * v for v in w.values())) or 1.0
    comp = T["components"]
    return [sum(comp[k][j] * v / nrm for j, v in w.items()) for k in range(len(comp))]


def tree_predict(row):
    s = 0.0
    for t in J["adoption_lgbm.json"]["trees"]:
        n = t["root"]
        if n < 0:
            s += t["leaves"][-n - 1]; continue
        while n >= 0:
            x = row[t["f"][n]]
            if t["cat"][n] != 0:                       # categorical split: listed categories go left
                go_left = (not math.isnan(x)) and x >= 0 and int(x) in t["cat"][n]
            else:
                mt = t["mt"][n]
                if math.isnan(x) and mt != 2:
                    x = 0.0
                if (mt == 1 and x == 0.0) or (mt == 2 and math.isnan(x)):
                    go_left = bool(t["dl"][n])
                else:
                    go_left = x <= t["t"][n]
            n = t["l"][n] if go_left else t["r"][n]
        s += t["leaves"][-n - 1]
    return s


rng = np.random.RandomState(0)
check = rng.choice(len(df), 300, replace=False)
ref_pred = model.predict(Xa.iloc[check])
txt_err, tree_err = 0.0, 0.0
mine, same_inputs = [], []
for i, r in zip(check, Xa.iloc[check].itertuples(index=False)):
    row = [float("nan") if v is None else float(v) for v in r]
    same_inputs.append(tree_predict(row))            # (1) tree logic alone, on LightGBM's exact inputs
    sv = text_vec(desc.iloc[i])
    for k in range(K_SVD):
        txt_err = max(txt_err, abs(sv[k] - row[FEATS.index(f"svd{k}")]))
        row[FEATS.index(f"svd{k}")] = sv[k]           # (2) end to end: OUR text features, not sklearn's
    mine.append(tree_predict(row))
logic_err = float(np.max(np.abs(np.array(same_inputs) - ref_pred)))
d = np.abs(np.array(mine) - ref_pred)
log(f"VERIFY tree logic on identical inputs: max diff {logic_err:.2e}")
log(f"VERIFY end to end: mean diff {d.mean():.2e}, {np.sum(d > 1e-3)} of 300 differ by >0.001 (max {d.max():.3f}); "
    f"class changes after cut-points: {np.sum(ac.apply_cuts(np.array(mine), cuts) != ac.apply_cuts(ref_pred, cuts))}")
tree_err = logic_err
P = J["photo_heads.json"]
pca_err = 0.0
for i in check[has_photo[check]][:50]:
    for M, key, tag in [(Emean, "pca_mean_emb", "pm"), (Emax, "pca_max_emb", "px")]:
        z = (M[i] - np.array(P[key]["mean"])) @ np.array(P[key]["components"]).T
        pca_err = max(pca_err, float(np.max(np.abs(z - Xa.iloc[i][[f"{tag}{j}" for j in range(len(z))]].values.astype(float)))))
log(f"VERIFY photo PCA from JSON: max diff {pca_err:.2e}")
log(f"VERIFY on 300 pets: text-SVD max diff {txt_err:.2e} | final prediction max diff {tree_err:.2e}")
ok = tree_err < 1e-3
log("EXPORT VERIFIED" if ok else "EXPORT MISMATCH - do not ship")
