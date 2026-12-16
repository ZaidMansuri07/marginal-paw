"""Step 1: Pawpularity baselines (mean, flags-only models) with 5-fold CV."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
import lightgbm as lgb

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
CSV = _MAIN + "/data/raw/petfinder-pawpularity-score/train.csv"
df = pd.read_csv(CSV)
y = df["Pawpularity"].values
X = df.drop(columns=["Id", "Pawpularity"])

print("rows:", len(df))
print("target mean %.2f  std %.2f  min %d  max %d" % (y.mean(), y.std(), y.min(), y.max()))
print("share at 100: %.1f%%" % (100 * (y == 100).mean()))
print("\nflag prevalence:")
print(X.mean().round(3).to_string())
print("\ncorrelation of each flag with score:")
print(X.apply(lambda c: np.corrcoef(c, y)[0, 1]).round(3).sort_values().to_string())

kf = KFold(5, shuffle=True, random_state=42)
def cv(make, name):
    rmses = []
    for tr, va in kf.split(X):
        m = make()
        if m is None:
            pred = np.full(len(va), y[tr].mean())
        else:
            m.fit(X.iloc[tr], y[tr])
            pred = m.predict(X.iloc[va])
        rmses.append(np.sqrt(np.mean((y[va] - pred) ** 2)))
    print("%-22s RMSE %.3f (+/- %.3f)" % (name, np.mean(rmses), np.std(rmses)))

print("\n5-fold CV RMSE (lower is better):")
cv(lambda: None, "mean baseline")
cv(lambda: Ridge(alpha=10), "ridge on 12 flags")
cv(lambda: lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=8,
                             min_child_samples=50, verbose=-1), "lightgbm on 12 flags")
