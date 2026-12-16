"""Step 5: does a CLIP image embedding predict Pawpularity? 5-fold CV vs the mean baseline."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.decomposition import PCA

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
ROOT = _MAIN + "/data"
df = pd.read_csv(ROOT + r"\raw\petfinder-pawpularity-score\train.csv")
y = df["Pawpularity"].values.astype(float)
E = np.load(ROOT + r"\clip_b32_train.npy")
flags = df.drop(columns=["Id", "Pawpularity"]).values.astype(float)
print("embeddings:", E.shape, "| target std %.2f" % y.std())

kf = KFold(5, shuffle=True, random_state=42)

def cv(make, X, name):
    oof = np.zeros(len(y))
    for tr, va in kf.split(X):
        m = make().fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    rmse = np.sqrt(np.mean((y - oof) ** 2))
    print("%-34s RMSE %.3f" % (name, rmse), flush=True)
    return oof

base = np.sqrt(np.mean((y - y.mean()) ** 2))
print("mean baseline                      RMSE %.3f" % base)
for a in (10, 30, 100):
    cv(lambda a=a: Ridge(alpha=a), E, f"ridge on CLIP (alpha={a})")
cv(lambda: SVR(C=1.0, epsilon=2.0), E, "SVR rbf on CLIP (C=1)")
cv(lambda: SVR(C=3.0, epsilon=2.0), E, "SVR rbf on CLIP (C=3)")
X2 = np.hstack([E, flags])
cv(lambda: Ridge(alpha=30), X2, "ridge on CLIP + flags")
