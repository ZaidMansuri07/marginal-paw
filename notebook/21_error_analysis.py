"""Step 21: error analysis, fairness check and the "same budget" proof for the SHIPPED app model (variant E:
app inputs only, DINOv2 photo features, LightGBM categorical). All numbers use out-of-fold predictions
(data/oof_app_E.npy): every pet is scored by a model that never saw that pet or any pet of the same rescuer.

  1. Same budget proof: a shelter can sponsor 20% of its pets. How many of the pets that really got stuck
     (AdoptionSpeed 4 = not adopted in 100 days) does it reach with our ranking vs random vs simple no-ML rules?
     95% ranges from a rescuer-level bootstrap (resample whole rescuers, 2,000 times).
  2. Inside one shelter: rank each big rescuer's OWN pets (rescuers with >= 10 pets), like the app does.
  3. Subgroups (fairness): does the flag miss stuck pets more often in some groups (missed help), or flag a group
     far more than it really gets stuck (stigma risk)?
  4. Biggest misses: what do "surprise stuck" and "surprise fast" pets look like?
  5. Confusion matrix (honest cut-points) and train vs never-seen gap (refits the 5 folds)."""
import os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adoption_common as ac

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
DATA = _MAIN + "/data"
THREADS = int(os.environ.get("THREADS", 6))
B = int(os.environ.get("BOOT", 2000))
pd.set_option("display.width", 200)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)

df, X, desc, y, groups = ac.load()
oof = np.load(DATA + "\\" + os.environ.get("OOF", "oof_app_E.npy"))  # OOF=oof_app_E_stu_tinyvit5m.npy for the small photo model
assert len(oof) == len(y)
stuck = (y == 4).astype(int)
n = len(y)
thr = np.quantile(oof, 0.8)  # same rule as the app: top 20% of predicted slowness
flag = oof >= thr
log(f"pets {n:,} | really stuck {stuck.mean():.1%} | flagged {flag.mean():.1%} | stuck among flagged {stuck[flag].mean():.1%}")

# ---------------------------------------------------------------- 1. same budget, global ranking + bootstrap
rng = np.random.default_rng(0)
tieb = rng.random(n)  # random tie-break for the simple rules
words = desc.str.split().str.len().fillna(0).values
RULES = {
    "our model (app inputs only)": oof,
    "oldest pets first": df.Age.values + 1e-3 * tieb,
    "fewest photos first": -df.PhotoAmt.values + 1e-3 * tieb,
    "shortest description first": -words + 1e-3 * tieb,
    "adults (>=1 yr) with few photos": (df.Age.values >= 12) * 10 - df.PhotoAmt.clip(upper=9).values + 1e-3 * tieb,
}


def top20_stuck(score, idx):
    k = max(1, int(round(0.2 * len(idx))))
    s = score[idx]
    return stuck[idx[np.argpartition(-s, k - 1)[:k]]].mean()


all_idx = np.arange(n)
point = {k: top20_stuck(v, all_idx) for k, v in RULES.items()}
resc = pd.Series(groups)
members = resc.groupby(resc).indices
keys = np.array(list(members))
boot = {k: [] for k in RULES}
boot_base = []
for b in range(B):
    pick = rng.choice(len(keys), len(keys), replace=True)
    idx = np.concatenate([members[keys[i]] for i in pick])
    boot_base.append(stuck[idx].mean())
    for k, v in RULES.items():
        boot[k].append(top20_stuck(v, idx))
boot_base = np.array(boot_base)
ci = lambda a: f"{np.percentile(a, 2.5):.1%} - {np.percentile(a, 97.5):.1%}"
rows = []
for k in RULES:
    a = np.array(boot[k])
    rows.append({"how the 20% are chosen": k, "really stuck among chosen": f"{point[k]:.1%}", "95% range": ci(a),
                 "x vs random": f"{point[k] / stuck.mean():.2f} ({np.percentile(a / boot_base, 2.5):.2f}-{np.percentile(a / boot_base, 97.5):.2f})"})
rows.append({"how the 20% are chosen": "random pick", "really stuck among chosen": f"{stuck.mean():.1%}", "95% range": ci(boot_base), "x vs random": "1.00"})
log("1. SAME BUDGET (sponsor 20% of pets), global ranking, rescuer bootstrap x" + str(B))
print(pd.DataFrame(rows).to_string(index=False))
best_rule = max([k for k in RULES if k != "our model (app inputs only)"], key=lambda k: point[k])
gain = np.array(boot["our model (app inputs only)"]) - np.array(boot[best_rule])
log(f"   model minus best simple rule ({best_rule}): {100 * (point['our model (app inputs only)'] - point[best_rule]):+.1f} points "
    f"(95% range {100 * np.percentile(gain, 2.5):+.1f} to {100 * np.percentile(gain, 97.5):+.1f}); "
    f"per 100 sponsored pets: {100 * point['our model (app inputs only)']:.0f} truly stuck reached vs {100 * point[best_rule]:.0f} vs {100 * stuck.mean():.0f} random")

# ---------------------------------------------------------------- 2. inside one shelter
sizes = resc.map(resc.value_counts()).values
big = [members[k] for k in keys if len(members[k]) >= 10]
reached, base_n, flagged_n, aucs, w = 0, 0, 0, [], []
for idx in big:
    k = max(1, int(round(0.2 * len(idx))))
    top = idx[np.argsort(-oof[idx])[:k]]
    reached += stuck[top].sum(); flagged_n += k; base_n += stuck[idx].mean() * k
    if 0 < stuck[idx].sum() < len(idx):
        aucs.append(roc_auc_score(stuck[idx], oof[idx])); w.append(len(idx))
log(f"2. INSIDE ONE SHELTER: {len(big)} rescuers with >= 10 pets ({sum(map(len, big)):,} pets). Each sponsors its own top 20%:")
print(f"   really stuck among chosen {reached / flagged_n:.1%} vs {base_n / flagged_n:.1%} if each picked at random "
      f"({reached / base_n:.2f}x). Ranking quality inside a shelter (weighted AUC): {np.average(aucs, weights=w):.3f} "
      f"(global AUC {roc_auc_score(stuck, oof):.3f})")

# ---------------------------------------------------------------- 3. subgroups
colors = {1: "black", 2: "brown", 3: "golden", 4: "yellow", 5: "cream", 6: "gray", 7: "white"}
states = pd.read_csv(ac.ROOT + r"\state_labels.csv").set_index("StateID")["StateName"].to_dict()
top_states = df.State.value_counts().index[:3]
G = pd.DataFrame({
    "type": df.Type.map({1: "dog", 2: "cat"}),
    "age": pd.cut(df.Age, [-1, 3, 12, 36, 1000], labels=["0-3 months", "4-12 months", "1-3 years", "3+ years"]).astype(str),
    "gender": df.Gender.map({1: "male", 2: "female", 3: "group, mixed"}),
    "listing": np.where(df.Quantity > 1, "group of pets", "single pet"),
    "breed": np.where(X.mixed_breed == 1, "mixed breed", "pure breed listed"),
    "main colour": df.Color1.map(colors).where(df.Color1.isin([1, 2, 7]), "other colour"),
    "health": df.Health.map({1: "healthy", 2: "minor injury", 3: "serious injury"}),
    "fee": np.where(df.Fee == 0, "free", "has fee"),
    "photos": pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"]).astype(str),
    "description words": pd.cut(words, [-1, 19, 59, 149, 10 ** 6], labels=["<20", "20-59", "60-149", "150+"]).astype(str),
    "state": df.State.map(states).where(df.State.isin(top_states), "other states"),
})
rows = []
for col in G.columns:
    for val, idx in G.groupby(col).indices.items():
        s, f = stuck[idx], flag[idx]
        rows.append({"group": col, "value": val, "pets": len(idx), "really stuck": s.mean(), "flagged": f.mean(),
                     "stuck among flagged": s[f].mean() if f.any() else np.nan,
                     "stuck pets flagged (recall)": f[s == 1].mean() if s.any() else np.nan,
                     "AUC in group": roc_auc_score(s, oof[idx]) if 0 < s.sum() < len(s) else np.nan,
                     "avg error (pred-true)": (oof[idx] - y[idx]).mean()})
S = pd.DataFrame(rows)
S.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "21_subgroups.csv"), index=False)
fmt = S.copy()
for c in ["really stuck", "flagged", "stuck among flagged", "stuck pets flagged (recall)"]:
    fmt[c] = (100 * fmt[c]).round(1)
fmt["AUC in group"] = fmt["AUC in group"].round(3); fmt["avg error (pred-true)"] = fmt["avg error (pred-true)"].round(2)
log("3. SUBGROUPS (percent). Overall: really stuck %.1f, flagged %.1f, recall %.1f" % (100 * stuck.mean(), 100 * flag.mean(), 100 * flag[stuck == 1].mean()))
print(fmt.to_string(index=False))
S["flag/stuck ratio"] = S["flagged"] / S["really stuck"]
big_g = S[S.pets >= 300]
log("   lowest recall (stuck pets most often MISSED):")
print(big_g.nsmallest(4, "stuck pets flagged (recall)")[["group", "value", "pets", "really stuck", "stuck pets flagged (recall)"]].round(3).to_string(index=False))
log("   most over-flagged relative to how often they really get stuck (stigma watch):")
print(big_g.nlargest(4, "flag/stuck ratio")[["group", "value", "pets", "really stuck", "flagged", "flag/stuck ratio"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- 4. biggest misses
prof = lambda m: pd.Series({"pets": int(m.sum()), "cats %": 100 * (df.Type[m] == 2).mean(), "age (months, median)": df.Age[m].median(),
                            "group listing %": 100 * (df.Quantity[m] > 1).mean(), "photos (median)": df.PhotoAmt[m].median(),
                            "description words (median)": np.median(words[m]), "free %": 100 * (df.Fee[m] == 0).mean(),
                            "mixed breed %": 100 * X.mixed_breed[m].mean(), "has video %": 100 * (df.VideoAmt[m] > 0).mean()})
q10, q90 = np.quantile(oof, [0.1, 0.9])
P = pd.DataFrame({"all pets": prof(np.ones(n, bool)),
                  "surprise stuck (pred fastest 10%, really stuck)": prof((oof <= q10) & (y == 4)),
                  "surprise fast (pred slowest 10%, adopted in a week)": prof((oof >= q90) & (y <= 1))}).round(1)
log("4. BIGGEST MISSES")
print(P.to_string())

# ---------------------------------------------------------------- 5. confusion matrix + train vs never-seen
half = np.random.RandomState(0).rand(n) < 0.5
pred = np.zeros(n, int)
for a, b in [(half, ~half), (~half, half)]:
    pred[b] = ac.apply_cuts(oof[b], ac.fit_cuts(oof[a], y[a]))
cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="predicted"), normalize="index").round(2)
log("5a. CONFUSION (rows = true class, share of that row). 0 = same day ... 4 = not adopted in 100 days")
print(cm.to_string())

if os.environ.get("SKIP_REFIT") != "1":
    pawp, Emean, Emax, has_photo = ac.photo_features(df, "dinov2_s_adoption_parts", "dinov2_s_ridge_clean.npz")
    for c in pawp.columns:
        X[c] = pawp[c].values
    X["sent_local_nsent"] = ac.local_sentence_count(desc).values
    Xv = X.drop(columns=["sent_score", "sent_mag", "sent_nsent", "rescuer_count"])

    def add_pca(Xtr, Xva, tr, va):
        Xtr, Xva = Xtr.copy(), Xva.copy()
        for M, k, tag in [(Emean, 32, "pm"), (Emax, 16, "px")]:
            pca = PCA(k, random_state=0).fit(M[tr[has_photo[tr]]])
            for Xs, ids in [(Xtr, tr), (Xva, va)]:
                Z = np.full((len(ids), k), np.nan); ok = has_photo[ids]; Z[ok] = pca.transform(M[ids[ok]])
                for j in range(k):
                    Xs[f"{tag}{j}"] = Z[:, j]
        return Xtr, Xva

    res = []
    for i, (tr, va) in enumerate(ac.folds(Xv, y, groups)):
        Xtr, Xva = ac.add_text_svd(Xv.iloc[tr], Xv.iloc[va], desc.iloc[tr], desc.iloc[va], max_features=2000)
        Xtr, Xva = add_pca(Xtr, Xva, tr, va)
        m = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=24, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, cat_smooth=20, min_data_per_group=50,
                              n_jobs=THREADS, verbose=-1).fit(Xtr, y[tr], categorical_feature=ac.CAT_COLS)
        ptr, pva = m.predict(Xtr), m.predict(Xva)
        res.append({"fold": i, "train RMSE": np.sqrt(np.mean((ptr - y[tr]) ** 2)), "never-seen RMSE": np.sqrt(np.mean((pva - y[va]) ** 2)),
                    "train stuck AUC": roc_auc_score(stuck[tr], ptr), "never-seen stuck AUC": roc_auc_score(stuck[va], pva)})
        log(f"   refit fold {i} done")
    R = pd.DataFrame(res)
    log("5b. TRAIN vs NEVER-SEEN (same 5 rescuer-grouped folds)")
    print(R.round(3).to_string(index=False))
    print(R.mean().round(3).to_string())
log("done")
