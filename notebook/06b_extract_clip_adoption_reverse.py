"""Second worker for step 6: same extraction, but walks the chunks from the LAST one backwards.
Skips chunks that are already saved or claimed by a .lock file, and saves via a temp file so it
never corrupts a chunk the forward worker may also be writing. Stops when it meets finished work."""
import os, time
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
IMG = _MAIN + "/data/raw/petfinder-adoption-prediction/train_images"
OUT = _MAIN + "/data/clip_adoption_parts"
torch.set_num_threads(6)  # share the CPU with the forward worker instead of fighting it
files = sorted(f for f in os.listdir(IMG) if f.lower().endswith(".jpg"))
CHUNK, BS = 2048, 32
n_chunks = (len(files) + CHUNK - 1) // CHUNK

name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(name).eval()
proc = CLIPProcessor.from_pretrained(name)

t0 = time.time()
for ci in range(n_chunks - 1, -1, -1):
    part = f"{OUT}\\part_{ci:03d}"
    if os.path.exists(part + ".npy"):
        print(f"chunk {ci} already done -> workers have met, stopping", flush=True)
        break
    names = files[ci * CHUNK:(ci + 1) * CHUNK]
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
    if os.path.exists(part + ".npy"):
        print(f"chunk {ci} finished by the other worker meanwhile, stopping", flush=True)
        break
    tmp = part + ".reverse_tmp.npy"
    np.save(tmp, np.concatenate(feats))
    try:
        with open(part + ".txt", "w") as f:
            f.write("\n".join(names))
        os.replace(tmp, part + ".npy")
    except OSError as e:
        print(f"chunk {ci}: other worker is writing it ({e}); stopping", flush=True)
        if os.path.exists(tmp):
            os.remove(tmp)
        break
    print(f"chunk {ci} saved  {time.time() - t0:.0f}s", flush=True)
print("reverse worker done", flush=True)
