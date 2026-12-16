"""Step 14: plain-language accuracy numbers from the saved out-of-fold (never-seen) predictions.
Adoption: exact-class accuracy, within-1-class accuracy, and the product question "can we spot pets that get stuck"
(AdoptionSpeed 4 = not adopted within 100 days). Pawpularity: average miss and "which of two photos is more popular"."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from adoption_common import apply_cuts, fit_cuts

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
y = pd.read_csv(D + r"\adoption_oof.csv")["y"].values.astype(int)
half = np.random.RandomState(0).rand(len(y)) < 0.5
print("AdoptionSpeed class shares:", np.round(np.bincount(y) / len(y), 3), "| n =", len(y))
print(f"Always guess the most common class: {np.bincount(y).max() / len(y):.1%} exact")
print(f"Random guess with the same class shares: {np.sum((np.bincount(y) / len(y)) ** 2):.1%} exact\n")


def honest_classes(oof):
    """Cut-points tuned on one half, applied to the other half (and swapped) - no peeking."""
    pred = np.zeros(len(y), int)
    for a, b in [(half, ~half), (~half, half)]:
        pred[b] = apply_cuts(oof[b], fit_cuts(oof[a], y[a]))
    return pred


stuck = (y == 4).astype(int)
k = int(0.2 * len(y))
print(f"{'model':<44} {'exact':>6} {'within1':>8} {'stuck AUC':>10} {'top-20% flagged really stuck':>29}")
for name, f in [("No photos (LightGBM categorical)", "oof_tab_lgb_categorical"),
                ("+ MobileCLIP photo features (research only)", "oof_photo_mclip_pca_lgb_categorical"),
                ("+ DINOv2-small photo features (app model)", "oof_photo_dino_pca_lgb_categorical"),
                ("+ OpenAI CLIP B/32 photo features", "oof_photo_clean_pca_lgb_categorical")]:
    oof = np.load(f"{D}\\{f}.npy")
    pred = honest_classes(oof)
    top = np.argsort(-oof)[:k]  # highest predicted speed value = slowest = most likely stuck
    print(f"{name:<44} {np.mean(pred == y):>6.1%} {np.mean(np.abs(pred - y) <= 1):>8.1%} "
          f"{roc_auc_score(stuck, oof):>10.3f} {stuck[top].mean():>29.1%}")
print(f"(by chance, {stuck.mean():.1%} of any 20% of pets are stuck)\n")

# ---- Pawpularity (MobileCLIP ridge, duplicate-grouped folds, same as step 11) ----
df = pd.read_csv(D + r"\raw\petfinder-pawpularity-score\train.csv")
t = df["Pawpularity"].values.astype(float)
n = len(t)
M = np.load(D + r"\mclip2s0_paw.npy").astype(np.float32)
B = np.load(D + r"\clip_b32_train.npy").astype(np.float32)
S = B @ B.T; np.fill_diagonal(S, 0)
r, c = np.where(np.triu(S > 0.95))
_, groups = connected_components(csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
del S
print("Pawpularity (1-100), never-seen photos:")
print(f"{'model':<34} {'RMSE':>6} {'avg miss':>9} {'corr':>6} {'picks more popular of 2 photos':>31}")
print(f"{'Guess the average':<34} {np.sqrt(np.mean((t - t.mean()) ** 2)):>6.2f} {np.mean(np.abs(t - t.mean())):>9.2f} {'0':>6} {'50.0%':>31}")
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
DN = np.load(D + r"\paw_dinov2_s.npy").astype(np.float32)
for name, E, mk in [("MobileCLIP2-S0 (research only)", M, lambda: Ridge(alpha=3)),
                    ("DINOv2-small (app model)", DN, lambda: make_pipeline(StandardScaler(), Ridge(alpha=3000))),
                    ("OpenAI CLIP B/32", B, lambda: Ridge(alpha=3))]:
    oof = np.zeros(n)
    for tr, va in GroupKFold(5).split(E, t, groups):
        oof[va] = mk().fit(E[tr], t[tr]).predict(E[va])
    tau = kendalltau(oof, t).statistic
    # share of photo pairs (with different true scores) put in the right order ~ (1 + tau_b) / 2
    print(f"{name:<34} {np.sqrt(np.mean((t - oof) ** 2)):>6.2f} {np.mean(np.abs(t - oof)):>9.2f} "
          f"{pearsonr(oof, t).statistic:>6.3f} {(1 + tau) / 2:>31.1%}")
