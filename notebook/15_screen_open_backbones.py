"""Step 15: licence-safe replacements for MobileCLIP2-S0 (whose Apple AMLR licence is research-only).
Candidates (licences checked on Hugging Face, Dec 16, 2026):
  - DINOv2 ViT-S/14   facebook/dinov2-small                        Apache-2.0  (22M params)
  - TinyCLIP ViT-8M   wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M       MIT         (8M image params)
  - MobileNetV4 conv-M timm/mobilenetv4_conv_medium.e500_r256_in1k  Apache-2.0  (9.7M params)
Each photo is decoded once and fed to all three. Preprocessing uses bilinear+antialias resizing so the browser
(canvas) can reproduce it. Then: duplicate-grouped 5-fold ridge on Pawpularity, same folds as steps 07/11/13."""
import os, sys, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
PAW = D + r"\raw\petfinder-pawpularity-score\train"
IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BL = T.InterpolationMode.BILINEAR
TF = {
    "dinov2_s": T.Compose([T.Resize(256, BL, antialias=True), T.CenterCrop(224), T.ToTensor(), T.Normalize(IN_MEAN, IN_STD)]),
    "tinyclip8m": T.Compose([T.Resize(224, BL, antialias=True), T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)]),
    "mnv4_m": T.Compose([T.Resize(269, BL, antialias=True), T.CenterCrop(256), T.ToTensor(), T.Normalize(IN_MEAN, IN_STD)]),
}


class Photos(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return tuple(TF[k](img) for k in TF)


def load_models():
    import timm
    from transformers import AutoModel, CLIPModel
    dino = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    tiny = CLIPModel.from_pretrained("wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M").eval()
    mnv4 = timm.create_model("mobilenetv4_conv_medium.e500_r256_in1k", pretrained=True, num_classes=0).eval()
    return dino, tiny, mnv4


def embed(dino, tiny, mnv4, xd, xt, xm):
    o = dino(pixel_values=xd)
    h = o.last_hidden_state
    ed = torch.cat([o.pooler_output, h[:, 1:].mean(1)], 1)  # CLS (layer-normed) + mean patch token = 768
    et = tiny.get_image_features(pixel_values=xt)
    et = et if torch.is_tensor(et) else et.pooler_output
    et = torch.nn.functional.normalize(et, dim=-1)
    em = mnv4(xm)
    return ed, et, em


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    df = pd.read_csv(D + r"\raw\petfinder-pawpularity-score\train.csv")
    out = {k: D + rf"\paw_{k}.npy" for k in TF}
    if not all(os.path.exists(p) for p in out.values()):
        dino, tiny, mnv4 = load_models()
        dl = DataLoader(Photos([f"{PAW}\\{i}.jpg" for i in df["Id"]]), batch_size=64, num_workers=4)
        acc = {k: [] for k in TF}
        t0 = time.time()
        with torch.inference_mode():
            for b, (xd, xt, xm) in enumerate(dl):
                for k, e in zip(TF, embed(dino, tiny, mnv4, xd, xt, xm)):
                    acc[k].append(e.float().numpy())
                if b % 20 == 0:
                    print(f"  batch {b}/{len(dl)}  {time.time() - t0:.0f}s", flush=True)
        for k in TF:
            np.save(out[k], np.concatenate(acc[k]).astype(np.float32))
        print(f"extraction done in {time.time() - t0:.0f}s", flush=True)

    # ---- evaluate: duplicate-grouped 5-fold ridge, same groups as before ----
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from scipy.stats import kendalltau
    y = df["Pawpularity"].values.astype(float)
    n = len(y)
    B = np.load(D + r"\clip_b32_train.npy").astype(np.float32)
    S = B @ B.T; np.fill_diagonal(S, 0)
    r, c = np.where(np.triu(S > 0.95))
    _, groups = connected_components(csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    del S
    folds = list(GroupKFold(5).split(B, y, groups))

    def cv(E, alpha):
        oof = np.zeros(n)
        for tr, va in folds:
            oof[va] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(E[tr], y[tr]).predict(E[va])
        return np.sqrt(np.mean((y - oof) ** 2)), oof

    print(f"\nPawpularity RMSE (dup-grouped 5-fold). Baseline 20.59 | MobileCLIP2-S0 18.12 | CLIP B/32 17.87")
    res = {}
    for k in TF:
        E = np.load(out[k])
        best = min((cv(E, a) + (a,) for a in (100, 300, 1000, 3000, 10000, 30000)), key=lambda z: z[0])
        rmse, oof, a = best
        res[k] = rmse
        print(f"{k:<12} dim {E.shape[1]:>5} | best alpha {a:>6} | RMSE {rmse:.3f} | "
              f"picks more popular of 2 photos {(1 + kendalltau(oof, y).statistic) / 2:.1%}", flush=True)
    # combos (concatenate features)
    E = np.concatenate([np.load(out[k]) for k in ("dinov2_s", "tinyclip8m")], 1)
    best = min((cv(E, a) + (a,) for a in (300, 1000, 3000, 10000, 30000)), key=lambda z: z[0])
    print(f"{'dino+tiny':<12} dim {E.shape[1]:>5} | best alpha {best[2]:>6} | RMSE {best[0]:.3f}", flush=True)
