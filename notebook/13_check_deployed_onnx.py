"""Step 13: score the ONNX file the app would actually ship.
Ridge is trained on PyTorch fp32 MobileCLIP2-S0 embeddings (training folds) and evaluated on embeddings
produced by the ONNX file (validation folds) - exactly what happens in the browser."""
import os, sys
import numpy as np
import pandas as pd
import onnxruntime as ort
import open_clip
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
paths = sys.argv[1:]
df = pd.read_csv(D + r"\raw\petfinder-pawpularity-score\train.csv")
y = df["Pawpularity"].values.astype(float)
n = len(y)
M = np.load(D + r"\mclip2s0_paw.npy").astype(np.float32)
B = np.load(D + r"\clip_b32_train.npy").astype(np.float32)
S = B @ B.T; np.fill_diagonal(S, 0)
r, c = np.where(np.triu(S > 0.95))
_, groups = connected_components(csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
del S, B
folds = list(GroupKFold(5).split(M, y, groups))
# must match extraction: pretrained cfg = mean 0 / std 1, bilinear (pretrained=None would give OpenAI-CLIP mean/std)
_m, _, pre = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b"); del _m
so = ort.SessionOptions(); so.intra_op_num_threads = 4


def score(Eval):
    oof = np.zeros(n)
    for tr, va in folds:
        oof[va] = Ridge(alpha=3).fit(M[tr], y[tr]).predict(Eval[va])
    return np.sqrt(np.mean((y - oof) ** 2))


print(f"PyTorch fp32 embeddings (reference): RMSE {score(M):.3f}", flush=True)
for p in paths:
    s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    out = []
    for i in range(0, n, 32):
        x = np.stack([pre(Image.open(f"{D}\\raw\\petfinder-pawpularity-score\\train\\{k}.jpg").convert("RGB")).numpy()
                      for k in df["Id"].iloc[i:i + 32]])
        out.append(s.run(None, {"pixels": x})[0])
    E = np.concatenate(out); E /= np.linalg.norm(E, axis=1, keepdims=True)
    cos = (E * M).sum(1)
    print(f"{os.path.basename(p):<40} {os.path.getsize(p) / 1e6:5.1f} MB | cos vs fp32 min {cos.min():.4f} mean {cos.mean():.4f} | RMSE {score(E):.3f}", flush=True)
