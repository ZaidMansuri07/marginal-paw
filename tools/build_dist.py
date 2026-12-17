"""Build dist/: the exact folder to upload to Cloudflare Pages (or Netlify). Run: python tools/build_dist.py

Copies app/ and leaves out what must not or need not ship:
  - fp32 / fp16 ONNX models (only the int8 model named in js/photo.js is used; the others are much bigger)
  - js/package.json (only for running the Node checks)
Then checks the result and stops with an error if anything is wrong:
  - every file under the 25 MiB Cloudflare Pages limit, fewer than 20,000 files
  - no competition data (.csv, .npy, .npz, .parquet, .zip, vectors.json) and no research-only model files
  - no full breed list (labels.json must be the short list from notebook/24)
  - _headers present with COOP/COEP (needed for multi-threaded WASM)
Prints a SHA-256 list (dist/SHA256SUMS.txt) so the deployed files can be compared with the repo.
"""
import hashlib, json, os, shutil, sys

MAIN = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC, OUT = os.path.join(MAIN, "app"), os.path.join(MAIN, "dist")
SKIP_NAMES = {"package.json", "Thumbs.db", ".DS_Store"}
SKIP_SUFFIX = ("_fp32.onnx", "_fp16.onnx")
BANNED_EXT = (".csv", ".npy", ".npz", ".parquet", ".zip", ".pkl", ".pt", ".safetensors")
BANNED_WORDS = ("mclip", "mobileclip", "research_only", "vectors.json", "my_cat")
LIMIT = 25 * 1024 * 1024

if os.path.exists(OUT):
    shutil.rmtree(OUT)
files = []
for d, _, names in os.walk(SRC):
    for n in names:
        if n in SKIP_NAMES or n.endswith(SKIP_SUFFIX):
            continue
        src = os.path.join(d, n)
        rel = os.path.relpath(src, SRC).replace("\\", "/")
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        files.append(rel)

for name in ("LICENSE", "NOTICE"):  # Apache-2.0: ship the licence and notices with the site
    shutil.copy2(os.path.join(MAIN, name), os.path.join(OUT, name + ".txt")); files.append(name + ".txt")

problems = []
total = 0
lines = []
for rel in sorted(files):
    p = os.path.join(OUT, rel)
    size = os.path.getsize(p); total += size
    low = rel.lower()
    if size >= LIMIT:
        problems.append(f"{rel} is {size / 2**20:.1f} MiB (limit 25 MiB)")
    if low.endswith(BANNED_EXT) or any(w in low for w in BANNED_WORDS):
        problems.append(f"{rel} looks like data or a research-only file")
    lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {rel}")
if len(files) >= 20000:
    problems.append(f"{len(files)} files (limit 20,000)")
labels = json.load(open(os.path.join(OUT, "models", "labels.json"), encoding="utf8"))
if len(labels["breeds"]) > 60 or "other_breed" not in labels:
    problems.append("labels.json is the full competition breed list: run notebook/24_app_labels.py")
hdr = open(os.path.join(OUT, "_headers"), encoding="utf8").read() if os.path.exists(os.path.join(OUT, "_headers")) else ""
if "Cross-Origin-Embedder-Policy" not in hdr or "Cross-Origin-Opener-Policy" not in hdr:
    problems.append("_headers is missing COOP/COEP")
import re  # the photo model file the app asks for (app/js/photo.js, ASSETS.model.local) must be in dist/
m = re.search(r'new URL\("\.\./models/([^"]+\.onnx)"', open(os.path.join(SRC, "js", "photo.js"), encoding="utf8").read())
if not m or not os.path.exists(os.path.join(OUT, "models", m.group(1))):
    problems.append(f"the int8 photo model named in js/photo.js ({m.group(1) if m else '?'}) is missing")
for rel in files:  # a photo model the app no longer asks for is dead weight on the host
    if rel.startswith("models/") and rel.endswith(".onnx") and m and rel != "models/" + m.group(1):
        problems.append(f"{rel} is not the photo model js/photo.js uses: remove it from app/models")

open(os.path.join(OUT, "SHA256SUMS.txt"), "w", encoding="utf8").write("\n".join(lines) + "\n")
print(f"dist/: {len(files)} files, {total / 1e6:.1f} MB")
for rel in sorted(files, key=lambda r: -os.path.getsize(os.path.join(OUT, r)))[:5]:
    print(f"  {os.path.getsize(os.path.join(OUT, rel)) / 2**20:6.2f} MiB  {rel}")
if problems:
    print("NOT READY:\n  " + "\n  ".join(problems))
    sys.exit(1)
print("DIST READY: upload the dist/ folder as it is.")
