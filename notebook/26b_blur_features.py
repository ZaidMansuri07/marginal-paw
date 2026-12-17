"""Step 26b: sharpness numbers that do not depend on how the browser resizes the photo.
Browsers resize with sharper filters than Python's bilinear (Chrome gave edge share 0.155 where PIL bilinear gave
0.129 on the same photo). So: average 2x2 pixel blocks of the 224 grey crop (-> 112x112) BEFORE the Laplacian, and
measure every Pawpularity photo with two resize filters (bilinear and Lanczos) so the blur head learns to ignore
the difference. Saves data/blur_feats_pooled.npz: feats[N, 2 filters, 3] = edge share (|Lap| > 10), Laplacian
variance, brightness p95 (of the full 224 grey crop)."""
import os, time
import numpy as np
import pandas as pd
from multiprocessing import Pool
from PIL import Image, ImageOps

_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"
RGB2Y = np.array([299, 587, 114], np.float32) / 1000


def grey224(im, k):
    w, h = im.size; s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), k, reducing_gap=None); w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)), np.float32) @ RGB2Y


def stats(g):
    p = g.reshape(112, 2, 112, 2).mean((1, 3))
    lap = 4 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]
    return [float((np.abs(lap) > 10).mean()), float(lap.var()), float(np.percentile(g, 95))]


def one(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return [stats(grey224(im, k)) for k in (Image.BILINEAR, Image.LANCZOS)]


if __name__ == "__main__":
    df = pd.read_csv(D + "/raw/petfinder-pawpularity-score/train.csv")
    paths = [f"{D}/raw/petfinder-pawpularity-score/train/{i}.jpg" for i in df["Id"]]
    t = time.time()
    with Pool(3) as pool:
        F = np.array(pool.map(one, paths, chunksize=64), np.float32)
    np.savez(D + "/blur_feats_pooled.npz", feats=F)
    print(f"{len(F)} photos in {time.time() - t:.0f}s; median edge share bilinear {np.median(F[:, 0, 0]):.3f} "
          f"lanczos {np.median(F[:, 1, 0]):.3f}; median Laplacian var {np.median(F[:, 0, 1]):.0f} vs {np.median(F[:, 1, 1]):.0f}")
