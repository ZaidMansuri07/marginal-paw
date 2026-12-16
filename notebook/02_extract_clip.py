"""Step 2: extract CLIP ViT-B/32 image embeddings for all Pawpularity train photos (CPU)."""
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
ROOT = _MAIN + "/data/raw/petfinder-pawpularity-score"
OUT = _MAIN + "/data/clip_b32_train.npy"
df = pd.read_csv(ROOT + r"\train.csv")
ids = df["Id"].tolist()

torch.set_num_threads(max(1, torch.get_num_threads()))
name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).eval()
proc = CLIPProcessor.from_pretrained(name)

BS = 32
feats = []
t0 = time.time()
with torch.no_grad():
    for i in range(0, len(ids), BS):
        imgs = [Image.open(f"{ROOT}\\train\\{x}.jpg").convert("RGB") for x in ids[i:i + BS]]
        inp = proc(images=imgs, return_tensors="pt")
        out = model.get_image_features(**inp)
        out = out.pooler_output if hasattr(out, "pooler_output") else out
        out = out / out.norm(dim=-1, keepdim=True)
        feats.append(out.cpu().numpy())
        if (i // BS) % 20 == 0:
            print(f"{i}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
np.save(OUT, np.concatenate(feats))
print("done", np.concatenate(feats).shape, f"{time.time() - t0:.0f}s")
