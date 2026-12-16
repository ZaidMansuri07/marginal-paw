"""Step 7: find near-duplicate Pawpularity photos, re-score with duplicates grouped, save final ridge."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
ROOT = _MAIN + "/data"
df = pd.read_csv(ROOT + r"\raw\petfinder-pawpularity-score\train.csv")
y = df["Pawpularity"].values.astype(float)
E = np.load(ROOT + r"\clip_b32_train.npy")
n = len(y)

S = E @ E.T
np.fill_diagonal(S, 0)
for thr in (0.99, 0.97, 0.95, 0.92):
    pairs = np.argwhere(np.triu(S > thr))
    print(f"pairs with cosine > {thr}: {len(pairs)}")

THR = 0.95
r, c = np.where(np.triu(S > THR))
adj = csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
ncomp, groups = connected_components(adj, directed=False)
sizes = np.bincount(groups)
print(f"\nthreshold {THR}: {ncomp} clusters; photos in a multi-photo cluster: {(sizes[groups] > 1).sum()}; biggest cluster: {sizes.max()}")
if len(r):
    d = np.abs(y[r] - y[c])
    print("mean |score diff| inside duplicate pairs: %.1f (random pair would be ~%.1f)" % (d.mean(), np.abs(y - np.roll(y, 1)).mean()))

def cv(alpha, splitter, **kw):
    oof = np.zeros(n)
    for tr, va in splitter.split(E, y, **kw):
        oof[va] = Ridge(alpha=alpha).fit(E[tr], y[tr]).predict(E[va])
    return np.sqrt(np.mean((y - oof) ** 2)), oof

print("\nRMSE (mean baseline 20.59):")
best = None
for a in (1, 3, 5, 10, 20):
    rr, _ = cv(a, KFold(5, shuffle=True, random_state=42))
    rg, oofg = cv(a, GroupKFold(5), groups=groups)
    print(f"alpha={a:<3} random-split {rr:.3f} | duplicate-grouped {rg:.3f}")
    if best is None or rg < best[0]:
        best = (rg, a, oofg)
print(f"\nbest grouped: alpha={best[1]} RMSE {best[0]:.3f}")
m = Ridge(alpha=best[1]).fit(E, y)
np.savez(ROOT + r"\pawpularity_ridge.npz", coef=m.coef_, intercept=m.intercept_, alpha=best[1])
print("saved final ridge (fit on all Pawpularity photos)")
