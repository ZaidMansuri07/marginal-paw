"""Step 16: for the chosen licence-safe backbone (env BACKBONE = dinov2_s | tinyclip8m | mnv4_m):
1) embed every adoption photo (resumable 4096-photo chunks, same layout as steps 06/10, so step 09 can read them)
2) fit the overlap-free Pawpularity ridge (StandardScaler folded into the weights, so step 09's E @ coef + b works)."""
import os, sys, time, glob, importlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
s15 = importlib.import_module("15_screen_open_backbones")
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
ADOPT = D + r"\raw\petfinder-adoption-prediction\train_images"
K = os.environ.get("BACKBONE", "dinov2_s")
OUT = D + rf"\{K}_adoption_parts"


class Photos(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        return s15.TF[K](img)


def load_one():
    if K == "dinov2_s":
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-small").eval()

        def f(x):
            o = m(pixel_values=x)
            return torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1)
    elif K == "tinyclip8m":
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained("wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M").eval()

        def f(x):
            e = m.get_image_features(pixel_values=x)
            e = e if torch.is_tensor(e) else e.pooler_output
            return torch.nn.functional.normalize(e, dim=-1)
    else:
        import timm
        m = timm.create_model("mobilenetv4_conv_medium.e500_r256_in1k", pretrained=True, num_classes=0).eval()
        f = m
    return f


def load_onnx(path):
    """ONNX Runtime on the exported fp32 file (cos 1.00000 vs PyTorch): lighter on RAM and faster on CPU."""
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("THREADS", 6))
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return lambda x: torch.from_numpy(s.run(None, {"pixels": x.numpy()})[0])


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 8)))
    f = load_onnx(os.environ["ONNX"]) if os.environ.get("ONNX") else load_one()
    WORKERS = int(os.environ.get("WORKERS", 4))
    os.makedirs(OUT, exist_ok=True)
    files = sorted(x for x in os.listdir(ADOPT) if x.lower().endswith(".jpg"))
    t0 = time.time()
    CHUNK = 4096
    for c in range(0, len(files), CHUNK):
        part = f"{OUT}\\part_{c // CHUNK:03d}"
        if os.path.exists(part + ".npy"):
            continue
        names = files[c:c + CHUNK]
        out = []
        with torch.inference_mode():
            for x in DataLoader(Photos([f"{ADOPT}\\{n}" for n in names]), batch_size=32, num_workers=WORKERS):
                out.append(f(x).float().numpy())
        np.save(part + ".tmp.npy", np.concatenate(out).astype(np.float32))
        os.replace(part + ".tmp.npy", part + ".npy")
        with open(part + ".txt", "w") as fh:
            fh.write("\n".join(names))
        print(f"adoption {min(c + CHUNK, len(files))}/{len(files)}  {time.time() - t0:.0f}s", flush=True)

    # ---- overlap-free Pawpularity ridge, scaler folded into the weights ----
    from sklearn.linear_model import Ridge
    y = pd.read_csv(D + r"\raw\petfinder-pawpularity-score\train.csv")["Pawpularity"].values.astype(float)
    E = np.load(D + rf"\paw_{K}.npy").astype(np.float64)
    B = np.load(D + r"\clip_b32_train.npy").astype(np.float32)
    A = np.concatenate([np.load(p) for p in sorted(glob.glob(D + r"\clip_adoption_parts\part_*.npy"))]).astype(np.float32)
    overlap = np.concatenate([(B[i:i + 2048] @ A.T).max(1) for i in range(0, len(B), 2048)]) > 0.95
    alpha = float(os.environ.get("ALPHA", 3000))
    mu, sd = E[~overlap].mean(0), E[~overlap].std(0) + 1e-8
    m = Ridge(alpha=alpha).fit((E[~overlap] - mu) / sd, y[~overlap])
    coef = m.coef_ / sd
    np.savez(D + rf"\{K}_ridge_clean.npz", coef=coef, intercept=m.intercept_ - (mu * coef).sum(), alpha=alpha,
             mu=mu, sd=sd)
    print(f"saved {K}_ridge_clean.npz (alpha {alpha}, removed {overlap.sum()} overlapping photos)  ALL DONE", flush=True)
