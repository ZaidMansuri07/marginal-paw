"""Step 11: Pawpularity with MobileCLIP2-S0 embeddings, scored exactly like CLIP B/32 (step 7):
duplicate-grouped folds, then an overlap-free ridge (Pawpularity photos that match an adoption photo removed)."""
import glob
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
y = pd.read_csv(D + r"\raw\petfinder-pawpularity-score\train.csv")["Pawpularity"].values.astype(float)
B = np.load(D + r"\clip_b32_train.npy").astype(np.float32)   # used only to define duplicates/overlap, same as before
M = np.load(D + r"\mclip2s0_paw.npy").astype(np.float32)
n = len(y)

# same duplicate clusters as step 7 (CLIP B/32 cosine > 0.95), so both models face identical folds
S = B @ B.T
np.fill_diagonal(S, 0)
r, c = np.where(np.triu(S > 0.95))
_, groups = connected_components(csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
del S

print("RMSE, duplicate-grouped 5-fold (mean baseline 20.59, CLIP B/32 best 17.87):")
best = None
for a in (0.3, 1, 3, 10):
    oof = np.zeros(n)
    for tr, va in GroupKFold(5).split(M, y, groups):
        oof[va] = Ridge(alpha=a).fit(M[tr], y[tr]).predict(M[va])
    rmse = np.sqrt(np.mean((y - oof) ** 2))
    print(f"  MobileCLIP2-S0 ridge alpha={a:<4} RMSE {rmse:.3f}")
    if best is None or rmse < best[0]:
        best = (rmse, a)
print(f"best alpha {best[1]}: RMSE {best[0]:.3f}")

A = np.concatenate([np.load(p) for p in sorted(glob.glob(D + r"\clip_adoption_parts\part_*.npy"))]).astype(np.float32)
overlap = np.concatenate([(B[i:i + 2048] @ A.T).max(1) for i in range(0, n, 2048)]) > 0.95
m = Ridge(alpha=best[1]).fit(M[~overlap], y[~overlap])
np.savez(D + r"\mclip2s0_ridge_clean.npz", coef=m.coef_, intercept=m.intercept_, alpha=best[1])
print(f"saved overlap-free ridge (removed {overlap.sum()} photos)")
