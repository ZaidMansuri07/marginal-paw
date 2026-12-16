"""Step 8: model bake-off on the rescuer-grouped split (tabular + text, no photos yet)."""
import sys, time
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
sys.path.insert(0, _MAIN + "/notebook")
import adoption_common as ac

OUT = _MAIN + "/data"
THREADS = 2  # leave CPU for the photo extraction running alongside

df, X, desc, y, groups = ac.load()
F = ac.folds(X, y, groups)
print("rows", len(y), "| features", X.shape[1], "+ 40 text SVD", flush=True)


def lgb_plain():
    return lgb.LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=24, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                             n_jobs=THREADS, verbose=-1)


MODELS = {
    "lgb_plain": lambda Xtr, ytr: lgb_plain().fit(Xtr, ytr),
    "lgb_categorical": lambda Xtr, ytr: lgb_plain().set_params(cat_smooth=20, min_data_per_group=50)
        .fit(Xtr, ytr, categorical_feature=ac.CAT_COLS),
    "xgboost": lambda Xtr, ytr: xgb.XGBRegressor(n_estimators=800, learning_rate=0.02, max_depth=5,
        subsample=0.8, colsample_bytree=0.6, min_child_weight=10, reg_lambda=5.0,
        tree_method="hist", n_jobs=THREADS).fit(Xtr, ytr),
    "catboost": lambda Xtr, ytr: CatBoostRegressor(iterations=1500, learning_rate=0.03, depth=6,
        l2_leaf_reg=5, loss_function="RMSE", thread_count=THREADS, verbose=0, random_seed=0)
        .fit(Xtr, ytr, cat_features=ac.CAT_COLS),
}

oofs = {k: np.zeros(len(y)) for k in MODELS}
t0 = time.time()
for k, (tr, va) in enumerate(F):
    Xtr, Xva = ac.add_text_svd(X.iloc[tr], X.iloc[va], desc.iloc[tr], desc.iloc[va])
    for name, fit in MODELS.items():
        oofs[name][va] = fit(Xtr, y[tr]).predict(Xva)
    print(f"fold {k} done  {time.time() - t0:.0f}s", flush=True)

print("\nResults (rescuer-grouped 5-fold; previous best QWK tuned 0.386):")
print(f"{'always predict mean':<34} RMSE {np.sqrt(np.mean((y - y.mean()) ** 2)):.3f} | QWK 0.000")
for name, oof in oofs.items():
    ac.report(name, oof, y)
    np.save(f"{OUT}\\oof_tab_{name}.npy", oof)
ens = np.mean([oofs["lgb_categorical"], oofs["xgboost"], oofs["catboost"]], axis=0)
ac.report("average(lgb_cat, xgb, catboost)", ens, y)
ens4 = np.mean(list(oofs.values()), axis=0)
ac.report("average(all 4)", ens4, y)
