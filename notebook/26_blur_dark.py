"""Step 26: calibrate a dark / blurry photo warning that the browser can compute exactly.
Input: the 224x224 centre crop the photo model already sees (cache from step 25), grey = (299R + 587G + 114B)/1000.
Blur metric candidates are scored against the human 'Blur' label in Pawpularity train.csv (AUC).
Dark: share of the photo that is very dark + overall brightness (no label exists; we report how many photos it flags)."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"
X = np.load(D + "/cache_256/paw.npy", mmap_mode="r")
df = pd.read_csv(D + "/raw/petfinder-pawpularity-score/train.csv")
y = df["Blur"].values
print(f"{len(y)} photos, {y.mean():.1%} labelled blurry by people")


def stats(img):
    g = (img[16:240, 16:240].astype(np.float32) @ np.array([299, 587, 114], np.float32)) / 1000  # 224x224 grey
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    a = np.abs(lap)
    return dict(lap_var=lap.var(), lap_p99=np.percentile(a, 99), lap_p95=np.percentile(a, 95),
                edge_frac=(a > 20).mean(), norm_var=lap.var() / (g.var() + 1.0),
                mean=g.mean(), p90=np.percentile(g, 90), dark_frac=(g < 40).mean())


S = pd.DataFrame([stats(X[i]) for i in range(len(X))])
for k in ["lap_var", "lap_p99", "lap_p95", "edge_frac", "norm_var"]:
    auc = roc_auc_score(y, -np.log1p(S[k]))
    print(f"blur metric {k:<10} AUC {auc:.3f}")
best = max(["lap_var", "lap_p99", "lap_p95", "edge_frac", "norm_var"], key=lambda k: roc_auc_score(y, -np.log1p(S[k])))
v = S[best].values
print(f"\nbest: {best}. Warn when below a cut-off:")
for q in [0.02, 0.03, 0.05, 0.08, 0.10]:
    cut = np.quantile(v, q); flag = v < cut
    print(f"  flag lowest {q:.0%} (cut {cut:.2f}): {y[flag].mean():.0%} of flagged are labelled blurry, "
          f"catches {flag[y == 1].mean():.0%} of blurry photos")
print("\nDark: mean brightness and share of very dark pixels")
for m_cut, f_cut in [(45, 0.5), (55, 0.5), (60, 0.6), (70, 0.6)]:
    flag = (S["mean"] < m_cut) & (S["dark_frac"] > f_cut)
    print(f"  mean < {m_cut} and > {f_cut:.0%} very dark pixels: flags {flag.mean():.1%} of photos ({flag.sum()})")
S["Blur"] = y
S.to_csv(D + "/blur_dark_stats.csv", index=False)
