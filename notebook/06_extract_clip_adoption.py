"""Step 6: CLIP embeddings for every adoption-train photo (resumable, saved in chunks)."""
import os, time
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
IMG = _MAIN + "/data/raw/petfinder-adoption-prediction/train_images"
OUT = _MAIN + "/data/clip_adoption_parts"
os.makedirs(OUT, exist_ok=True)
files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".jpg"))
print("photos:", len(files), flush=True)

name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).eval()
proc = CLIPProcessor.from_pretrained(name)

CHUNK, BS = 2048, 32
t0 = time.time()
for c in range(0, len(files), CHUNK):
    part = f"{OUT}\\part_{c // CHUNK:03d}"
    if os.path.exists(part + ".npy"):
        continue
    names = files[c:c + CHUNK]
    feats = []
    with torch.no_grad():
        for i in range(0, len(names), BS):
            imgs = []
            for fn in names[i:i + BS]:
                try:
                    imgs.append(Image.open(f"{IMG}\\{fn}").convert("RGB"))
                except Exception:
                    imgs.append(Image.new("RGB", (224, 224)))
            out = model.get_image_features(**proc(images=imgs, return_tensors="pt"))
            out = out.pooler_output if hasattr(out, "pooler_output") else out
            feats.append((out / out.norm(dim=-1, keepdim=True)).numpy())
    np.save(part + ".npy", np.concatenate(feats))
    with open(part + ".txt", "w") as f:
        f.write("\n".join(names))
    print(f"{min(c + CHUNK, len(files))}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
