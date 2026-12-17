"""Step 25: decode photos once into a uint8 cache for fast GPU distillation.
Each photo: shortest side -> 256 (bilinear, antialias, same as the browser), centre-crop 256x256, RGB uint8.
A centre 224 crop of this cache equals the app's preprocessing (resize 256, centre-crop 224).
Usage: python 25_cache_images.py <name> <list.txt with one image path per line>
Writes data/cache_256/<name>.u8 (N x 256 x 256 x 3 memmap) and <name>.txt (paths, same order).
Uses 3 worker processes to stay inside the laptop's RAM budget."""
import os, sys, time
import numpy as np
from multiprocessing import Pool
from PIL import Image, ImageOps

_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = _MAIN + "/data/cache_256"


def load(path):
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        w, h = im.size; s = 256 / min(w, h)
        im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR, reducing_gap=None)
        w, h = im.size; l, t = (w - 256) // 2, (h - 256) // 2
        return np.asarray(im.crop((l, t, l + 256, t + 256)), dtype=np.uint8), True
    except Exception:
        return np.zeros((256, 256, 3), np.uint8), False


if __name__ == "__main__":
    name, lst = sys.argv[1], sys.argv[2]
    paths = [p.strip() for p in open(lst, encoding="utf-8") if p.strip()]
    os.makedirs(OUT, exist_ok=True)
    # Write the .npy header, then plain file writes with an fsync every 500 photos. (Writing through a 14 GB
    # memmap let Windows pile up unwritten pages, and free RAM fell below 1.5 GB.)
    fn = f"{OUT}/{name}.npy"
    with open(fn, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": "|u1", "fortran_order": False, "shape": (len(paths), 256, 256, 3)})
        start = f.tell()
    ok = np.zeros(len(paths), bool); t0 = time.time()
    with open(fn, "r+b") as f, Pool(3) as pool:
        f.seek(start)
        for i, (a, good) in enumerate(pool.imap(load, paths, chunksize=32)):
            f.write(a.tobytes()); ok[i] = good
            if i % 500 == 499: f.flush(); os.fsync(f.fileno())
            if i % 5000 == 0: print(f"[{time.time() - t0:6.0f}s] {i}/{len(paths)}", flush=True)
        f.flush(); os.fsync(f.fileno())
    with open(f"{OUT}/{name}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(paths))
    np.save(f"{OUT}/{name}_ok.npy", ok)
    print(f"done {len(paths)} photos, {(~ok).sum()} unreadable, {time.time() - t0:.0f}s", flush=True)
