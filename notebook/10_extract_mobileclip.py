"""Step 10: MobileCLIP2-S0 image embeddings (small, phone-friendly model) for both datasets.
Pawpularity photos first (saved as one file), then every adoption photo (resumable chunks)."""
import os, time
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image
from timm.utils.model import reparameterize_model

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
DATA = _MAIN + "/data"
PAW = DATA + r"\raw\petfinder-pawpularity-score\train"
ADOPT = DATA + r"\raw\petfinder-adoption-prediction\train_images"
OUT_PAW = DATA + r"\mclip2s0_paw.npy"
OUT_ADOPT = DATA + r"\mclip2s0_adoption_parts"
THREADS = int(os.environ.get("THREADS", "6"))


class Photos(torch.utils.data.Dataset):
    def __init__(self, paths, pre):
        self.paths, self.pre = paths, pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        return self.pre(img)


def embed(model, pre, paths):
    dl = torch.utils.data.DataLoader(Photos(paths, pre), batch_size=64, num_workers=3)
    out = []
    with torch.no_grad():
        for x in dl:
            f = model.encode_image(x)
            out.append((f / f.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    model, _, pre = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
    model = reparameterize_model(model.eval())

    t0 = time.time()
    if not os.path.exists(OUT_PAW):
        ids = pd.read_csv(DATA + r"\raw\petfinder-pawpularity-score\train.csv")["Id"]
        E = embed(model, pre, [f"{PAW}\\{i}.jpg" for i in ids])
        np.save(OUT_PAW, E)
        print(f"PAWPULARITY DONE {E.shape} {time.time() - t0:.0f}s", flush=True)

    os.makedirs(OUT_ADOPT, exist_ok=True)
    files = sorted(f for f in os.listdir(ADOPT) if f.lower().endswith(".jpg"))
    CHUNK = 4096
    for c in range(0, len(files), CHUNK):
        part = f"{OUT_ADOPT}\\part_{c // CHUNK:03d}"
        if os.path.exists(part + ".npy"):
            continue
        names = files[c:c + CHUNK]
        E = embed(model, pre, [f"{ADOPT}\\{n}" for n in names])
        np.save(part + ".npy", E)
        with open(part + ".txt", "w") as f:
            f.write("\n".join(names))
        print(f"adoption {min(c + CHUNK, len(files))}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    print("ALL DONE", flush=True)
