"""Step 31: can the distilled small model (step 28) replace DINOv2-small in the app WITHOUT losing accuracy?
Everything is measured on the file the browser would run (int8 ONNX), never on PyTorch alone:
  1. export the student to ONNX (input "pixels" 1x3x224x224, output "embedding" 768, same preprocessing as today)
  2. int8 weight-only, keeping the most sensitive tensors fp16 (same recipe as step 17); size must be 6-9 MB
  3. embed all 9,912 Pawpularity photos and all 58,311 adoption photos with that int8 file (CPU, as a phone would)
  4. Pawpularity RMSE + pairs (duplicate-grouped 5-fold ridge) vs the shipped DINOv2 int8 numbers
  5. pet check (ImageNet head on the 768 numbers): non-pet images caught, real photos wrongly flagged, dog vs cat
  6. files for step 18/19: data/<K>_adoption_parts, data/paw_<K>.npy, data/<K>_ridge_clean.npz (K = stu_<tag>)
Adoption QWK / AUC / top-20% come from step 18 run with EMB_DIR/RIDGE pointing at these files.
Usage (gpuenv or system python): 31_student_eval.py --tag tinyvit5m --student tiny_vit_5m_224.dist_in22k_ft_in1k"""
import os, sys, glob, json, time, argparse, importlib
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--student", required=True)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--skip_embed", action="store_true")
ap.add_argument("--weights", default="best.pt", help="state dict file inside data/distill/<tag>")
ap.add_argument("--only_export", action="store_true", help="stop after writing student_int8.onnx (quick screen)")
a = ap.parse_args()
_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"; C = D + "/cache_256"; OUT = D + f"/distill/{a.tag}"; K = f"stu_{a.tag}"
T0 = time.time()
def log(*x):
    s = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(v) for v in x)
    print(s, flush=True); open(OUT + "/eval_log.txt", "a", encoding="utf-8").write(s + "\n")
torch.set_num_threads(a.threads)
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1); STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)

class Cache:  # plain reads (no memory map), rows are 256x256 uint8 photos; the model sees the centre 224 like the app
    def __init__(self, fn):
        m = np.load(fn, mmap_mode="r"); self.n, self.off = len(m), m.offset; del m
        self.f = open(fn, "rb", buffering=0); self.sz = 256 * 256 * 3
    def rows(self, i0, i1):
        out = np.empty((i1 - i0, 256, 256, 3), np.uint8); self.f.seek(self.off + i0 * self.sz); self.f.readinto(out); return out
def pixels(u8):
    return ((u8[:, 16:240, 16:240].transpose(0, 3, 1, 2).astype(np.float32) / 255 - MEAN) / STD).astype(np.float32)

# ---------- 1. export ----------
import timm
class Student(nn.Module):
    def __init__(self, name):
        super().__init__(); self.b = timm.create_model(name, pretrained=False, num_classes=0); self.proj = nn.Linear(self.b.num_features, 768)
    def forward(self, x): return self.proj(self.b(x))
st = Student(a.student); st.load_state_dict(torch.load(OUT + "/" + a.weights, map_location="cpu")); st.eval()
fp32 = OUT + "/student_fp32.onnx"
torch.onnx.export(st, torch.randn(1, 3, 224, 224), fp32, input_names=["pixels"], output_names=["embedding"],
                  dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)
log(f"exported fp32 ONNX {os.path.getsize(fp32) / 1e6:.1f} MB")
paw = Cache(C + "/paw.npy"); adopt = Cache(C + "/adopt.npy")
x_eval = pixels(adopt.rows(1000, 1200)); x_scan = pixels(adopt.rows(5000, 5064))  # adoption photos: no Pawpularity leakage
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
def run(m, x, bs=32):
    s = ort.InferenceSession(m, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"pixels": x[i:i + bs]})[0] for i in range(0, len(x), bs)])
def cos(u, v): return (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
with torch.inference_mode(): ref_t = st(torch.from_numpy(x_eval)).numpy()
log(f"fp32 ONNX vs PyTorch: min cos {cos(run(fp32, x_eval), ref_t).min():.5f}")

# ---------- 2. int8 weight-only, most sensitive tensors fp16 ----------
base = onnx.load(fp32)
W = {i.name: numpy_helper.to_array(i) for i in base.graph.initializer if i.data_type == TensorProto.FLOAT}
cands = [n for n, w in W.items() if w.ndim >= 2 and w.size >= 1024]
big1d = [n for n, w in W.items() if n not in cands and w.size >= 1024]
def q8(w):
    best = None
    for ax in ([0, 1] if w.ndim == 2 else [0]):
        red = tuple(i for i in range(w.ndim) if i != ax); s = np.abs(w).max(axis=red) / 127.0; s[s == 0] = 1.0
        shp = [1] * w.ndim; shp[ax] = -1; q = np.clip(np.round(w / s.reshape(shp)), -127, 127).astype(np.int8)
        err = float(np.mean((q * s.reshape(shp) - w) ** 2))
        if best is None or err < best[0]: best = (err, q, s.astype(np.float32), ax)
    return best[1:]
Q = {n: q8(W[n]) for n in cands}
def build(int8_names, fp16_names):
    m = onnx.ModelProto(); m.CopyFrom(base); g = m.graph; inits, pre = [], []
    for init in g.initializer:
        n = init.name
        if n in int8_names:
            q, s, ax = Q[n]
            inits += [numpy_helper.from_array(q, n + "__q"), numpy_helper.from_array(s, n + "__s"), numpy_helper.from_array(np.zeros(len(s), np.int8), n + "__z")]
            pre.append(helper.make_node("DequantizeLinear", [n + "__q", n + "__s", n + "__z"], [n], axis=ax, name=n + "__dq"))
        elif n in fp16_names:
            inits.append(numpy_helper.from_array(W[n].astype(np.float16), n + "__fp16"))
            pre.append(helper.make_node("Cast", [n + "__fp16"], [n], to=TensorProto.FLOAT, name=n + "__cast"))
        else: inits.append(init)
    del g.initializer[:]; g.initializer.extend(inits); nodes = pre + list(g.node); del g.node[:]; g.node.extend(nodes)
    return m
ref_eval, ref_scan = run(fp32, x_eval), run(fp32, x_scan)
sens = sorted(((1 - cos(run(build({n}, set()).SerializeToString(), x_scan), ref_scan).mean(), n) for n in cands), reverse=True)
log(f"sensitivity scan: {len(cands)} tensors; most sensitive: " + ", ".join(f"{n} {d:.4f}" for d, n in sens[:4]))
chosen = None
for k in (0, 2, 4, 6, 8, 12, 16, 24, 32):
    keep = {n for _, n in sens[:k]}; m = build(set(cands) - keep, keep | set(big1d)); b = m.SerializeToString()
    c = cos(run(b, x_eval), ref_eval)
    log(f"int8, top-{k:<2} kept fp16: {len(b) / 1e6:5.2f} MB, min cos {c.min():.4f}, mean cos {c.mean():.4f}")
    if c.mean() >= 0.995 and c.min() >= 0.97: chosen = (k, m, len(b)); break
if not chosen: chosen = (k, m, len(b)); log("WARNING: no setting reached mean cos 0.995; using the last one")
p8 = OUT + "/student_int8.onnx"; onnx.checker.check_model(chosen[1]); onnx.save(chosen[1], p8)
log(f"saved {p8}: {os.path.getsize(p8) / 1e6:.2f} MB ({os.path.getsize(p8):,} bytes), top-{chosen[0]} tensors fp16")
if a.only_export: sys.exit(0)

# ---------- 3. embed with the int8 file ----------
sess = ort.InferenceSession(p8, so, providers=["CPUExecutionProvider"])
def embed_cache(cache, i0, i1, bs=64, tag=""):
    out, t = [], time.time()
    for i in range(i0, i1, bs):
        out.append(sess.run(None, {"pixels": pixels(cache.rows(i, min(i + bs, i1)))})[0])
        if tag and (i - i0) % (bs * 100) == 0 and i > i0: log(f"  {tag}: {i - i0:,}/{i1 - i0:,} ({(i - i0) / (time.time() - t):.0f} photos/s)")
    return np.concatenate(out).astype(np.float32)
pawf = D + f"/paw_{K}.npy"
if not (a.skip_embed and os.path.exists(pawf)):
    t = time.time(); Ep = embed_cache(paw, 0, paw.n); np.save(pawf, Ep)
    log(f"Pawpularity photos embedded: {len(Ep):,} in {time.time() - t:.0f}s ({len(Ep) / (time.time() - t):.0f} photos/s on {a.threads} CPU threads)")
Ep = np.load(pawf)
names = [os.path.basename(l.strip()) for l in open(C + "/adopt_list.txt", encoding="utf-8") if l.strip()]
dino_names = sum((open(f).read().split() for f in sorted(glob.glob(D + "/dinov2_s_adoption_parts/part_*.txt"))), [])
NT = len(dino_names); assert names[:NT] == dino_names, "cache order differs from the DINOv2 parts"
PD = D + f"/{K}_adoption_parts"; os.makedirs(PD, exist_ok=True)
for c0 in range(0, NT, 4096):
    part = f"{PD}/part_{c0 // 4096:03d}"
    if os.path.exists(part + ".npy"): continue
    E = embed_cache(adopt, c0, min(c0 + 4096, NT)); np.save(part + ".tmp.npy", E); os.replace(part + ".tmp.npy", part + ".npy")
    open(part + ".txt", "w").write("\n".join(dino_names[c0:c0 + 4096]))
    log(f"adoption photos embedded: {min(c0 + 4096, NT):,}/{NT:,}")
EA = np.concatenate([np.load(f) for f in sorted(glob.glob(PD + "/part_*.npy")) if not f.endswith(".tmp.npy")])

# ---------- 4. Pawpularity ----------
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import kendalltau
y = pd.read_csv(D + "/raw/petfinder-pawpularity-score/train.csv")["Pawpularity"].values.astype(float); n = len(y)
Bc = np.load(D + "/clip_b32_train.npy").astype(np.float32); S = Bc @ Bc.T; np.fill_diagonal(S, 0)
r, cc = np.where(np.triu(S > 0.95)); _, groups = connected_components(csr_matrix((np.ones(len(r)), (r, cc)), shape=(n, n)), directed=False)
del S
folds = list(GroupKFold(5).split(Ep, y, groups))
def paw_score(E):
    res = {}
    for alpha in (300, 1000, 3000, 10000):
        oof = np.zeros(n)
        for tr, va in folds: oof[va] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(E[tr], y[tr]).predict(E[va])
        res[alpha] = (float(np.sqrt(np.mean((y - oof) ** 2))), float((1 + kendalltau(oof, y).statistic) / 2))
    return res
R_stu = paw_score(Ep); R_dino = paw_score(np.load(D + "/paw_dinov2_s.npy").astype(np.float32))
a_stu = min(R_stu, key=lambda k: R_stu[k][0]); a_dino = min(R_dino, key=lambda k: R_dino[k][0])
log(f"Pawpularity, student int8:  RMSE {R_stu[a_stu][0]:.3f} pairs {R_stu[a_stu][1]:.1%} (alpha {a_stu}); at alpha 3000: {R_stu[3000][0]:.3f}")
log(f"Pawpularity, DINOv2 (PyTorch, same folds): RMSE {R_dino[a_dino][0]:.3f} pairs {R_dino[a_dino][1]:.1%} (alpha {a_dino}); shipped int8 file: 17.761")
# overlap-free ridge for the app (photos that also appear in the adoption data removed), scaler folded in
A = np.concatenate([np.load(p) for p in sorted(glob.glob(D + "/clip_adoption_parts/part_*.npy"))]).astype(np.float32)
overlap = np.concatenate([(Bc[i:i + 2048] @ A.T).max(1) for i in range(0, len(Bc), 2048)]) > 0.95
del A, Bc
E64 = Ep.astype(np.float64); mu, sd = E64[~overlap].mean(0), E64[~overlap].std(0) + 1e-8
rm = Ridge(alpha=float(a_stu)).fit((E64[~overlap] - mu) / sd, y[~overlap]); coef = rm.coef_ / sd
np.savez(D + f"/{K}_ridge_clean.npz", coef=coef, intercept=rm.intercept_ - (mu * coef).sum(), alpha=a_stu, mu=mu, sd=sd)
log(f"saved {K}_ridge_clean.npz (alpha {a_stu}, {overlap.sum()} overlapping photos left out)")

# ---------- 5. pet check ----------
ph = json.load(open(_MAIN + "/app/models/pet_head.json")); raw = np.fromfile(_MAIN + "/app/models/pet_head.bin", dtype=np.uint8)
Rr, Cc = ph["layout"]["weight_int8"]; W8 = raw[:Rr * Cc].view(np.int8).reshape(Rr, Cc).astype(np.float32)
scl = raw[Rr * Cc:Rr * Cc + 4 * Rr].view(np.float32); bia = raw[Rr * Cc + 4 * Rr:Rr * Cc + 8 * Rr].view(np.float32)
HW = W8 * scl[:, None]; DOG, CAT, TOPK = ph["dog_classes"], ph["cat_classes"], ph["top_k"]
def pet_rank(E):
    z = E @ HW.T + bia; bd, bc = z[:, DOG].max(1), z[:, CAT].max(1)
    return (z > np.maximum(bd, bc)[:, None]).sum(1), bd, bc
def pet_report(E_adopt, E_paw, label):
    rk, bd, bc = pet_rank(E_adopt); prk = pet_rank(E_paw)[0]
    df = pd.DataFrame({"file": dino_names, "dog": bd, "cat": bc}); df["PetID"] = df.file.str.rsplit("-", n=1).str[0]
    df["k"] = df.file.str.rsplit("-", n=1).str[1].str.replace(".jpg", "").astype(int)
    tr = pd.read_csv(D + "/raw/petfinder-adoption-prediction/train/train.csv", usecols=["PetID", "Type"])
    first = df[df.k == 1].merge(tr, on="PetID"); guess = np.where(first.dog >= first.cat, 1, 2)
    out = {"adoption_flagged_pct": round(100 * float((rk >= TOPK).mean()), 2), "pawpularity_flagged_pct": round(100 * float((prk >= TOPK).mean()), 2),
           "dog_vs_cat_first_photo_pct": round(100 * float((guess == first.Type).mean()), 1)}
    log(f"pet check ({label}): real photos wrongly flagged {out['adoption_flagged_pct']}% adoption, {out['pawpularity_flagged_pct']}% Pawpularity; "
        f"dog vs cat right on {out['dog_vs_cat_first_photo_pct']}% of pets")
    return out
pc_stu = pet_report(EA, Ep, "student")
pc_dino = pet_report(np.concatenate([np.load(f) for f in sorted(glob.glob(D + "/dinov2_s_adoption_parts/part_*.npy")) if not f.endswith(".tmp.npy")]),
                     np.load(D + "/paw_dinov2_s.npy"), "DINOv2 (today)")
import torchvision.transforms as T  # same as step 15/20: shortest side 256, centre 224
TF = T.Compose([T.Resize(256, T.InterpolationMode.BILINEAR, antialias=True), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
wall = sorted({f for f in glob.glob(r"C:\Windows\Web\**\*.jpg", recursive=True)} | set(glob.glob(r"C:\Windows\Web\**\*.png", recursive=True)))
rng = np.random.default_rng(0)
synth = {"grey": Image.new("RGB", (400, 300), (128, 128, 128)), "white": Image.new("RGB", (400, 300), "white"), "black": Image.new("RGB", (400, 300), "black"),
         "noise": Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))}
txt = Image.new("RGB", (400, 300), "white"); dr = ImageDraw.Draw(txt)
for yy in range(10, 290, 18): dr.text((10, yy), "Donate now! Bank transfer to account details below. Thank you", fill="black")
synth["text poster"] = txt
grad = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (300, 1)); synth["gradient"] = Image.fromarray(np.stack([grad, grad[:, ::-1], grad], 2))
nonpet = [Image.open(f).convert("RGB") for f in wall] + [im.convert("RGB") for im in synth.values()]
grey = lambda im: float(np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), np.float32).std())
NE = np.concatenate([sess.run(None, {"pixels": TF(im).numpy()[None]})[0] for im in nonpet])
caught = (pet_rank(NE)[0] >= TOPK) | (np.array([grey(im) for im in nonpet]) < ph["blank_std_below"])
log(f"pet check (student): non-pet images caught {int(caught.sum())} of {len(caught)} (DINOv2 today: 41 of 42)")

json.dump({"student": a.student, "int8_bytes": os.path.getsize(p8), "fp16_tensors": chosen[0],
           "paw_rmse": R_stu[a_stu][0], "paw_pairs": R_stu[a_stu][1], "paw_alpha": a_stu, "dino_paw_rmse_same_folds": R_dino[a_dino][0],
           "dino_paw_pairs": R_dino[a_dino][1], "pet_check": pc_stu, "pet_check_dino": pc_dino,
           "nonpet_caught": int(caught.sum()), "nonpet_total": len(caught)}, open(OUT + "/eval.json", "w"), indent=1)
log("ALL DONE")
