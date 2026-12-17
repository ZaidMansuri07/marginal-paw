"""Step 32c: one photo-model file for the app = frozen small model (output "embedding", the same 768 numbers as
step 31) + the wrong-photo branch of step 32b (output "kind", 4 logits). int8 weight-only, step 31 recipe.
Every number comes from that int8 file on the CPU, like the browser:
  fold models -> out-of-fold kind probabilities for the practice pictures and the 4,000 training listing photos;
  final model -> held-out listing photos, Pawpularity photos, AI-made pets (never trained on), 42 non-pet images.
Rules fixed BEFORE looking at the test numbers:
  - app probability = w * branch + (1 - w) * the step-29 MLP on the 768 numbers; w from out-of-fold ACCURACY only
  - warning threshold min_p = the lowest one at which the app warning (no-cat-or-dog OR kind) hits at most as many of
    the 6,000 held-out listing photos as the shipped DINOv2 app does (0.63%, step 29): same false-warning budget
Usage: 32c_kind_branch_export.py [run folder in data/kind_branch, e.g. v2]. Writes data/distill/tinyvit5m_kind[_run]/."""
import os, sys, glob, json, time
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np, torch, torch.nn as nn, timm, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto
from PIL import Image, ImageOps, ImageDraw
import torchvision.transforms as T
M = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = M + "/data"; C = D + "/cache_256"; RUN = sys.argv[1] if len(sys.argv) > 1 else ""
H = D + "/kind_branch"; HB_ = H + ("/" + RUN if RUN else ""); OUT = D + "/distill/tinyvit5m_kind" + ("_" + RUN if RUN else ""); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*x):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(v) for v in x); print(s, flush=True); open(OUT + "/eval_log.txt", "a", encoding="utf-8").write(s + "\n")
torch.set_num_threads(2)
class Student(nn.Module):
    def __init__(s):
        super().__init__(); s.b = timm.create_model("tiny_vit_5m_224.dist_in22k_ft_in1k", pretrained=False, num_classes=0); s.proj = nn.Linear(320, 768)
def load_student():
    st = Student(); st.load_state_dict(torch.load(D + "/distill/tinyvit5m/best.pt", map_location="cpu")); return st
class Branch(nn.Module):
    def __init__(s, stage, norm):
        super().__init__(); s.stage = stage; s.norm = norm; s.fc = nn.Linear(320, 4)
    def forward(s, y2): return s.fc(s.norm(s.stage(y2)).mean((2, 3)))
    @staticmethod
    def make(blocks=2):
        b = timm.create_model("tiny_vit_5m_224.dist_in22k_ft_in1k", pretrained=False, num_classes=0); st = b.stages[3]; st.blocks = st.blocks[:blocks]
        return Branch(st, b.head.norm)
    @staticmethod
    def load(fn, dev="cpu"):
        sd = torch.load(fn, map_location=dev); nb = len({k.split(".")[2] for k in sd if k.startswith("stage.blocks.")})
        br = Branch.make(nb); br.load_state_dict(sd); return br
class Combined(nn.Module):
    def __init__(s, st, br): super().__init__(); s.st, s.br = st, br
    def forward(s, x):
        b = s.st.b; y = b.patch_embed(x)
        for stg in b.stages[:3]: y = stg(y)
        return s.st.proj(b.forward_head(b.stages[3](y))), s.br(y)
def q8(w):
    best = None
    for ax in ([0, 1] if w.ndim == 2 else [0]):
        red = tuple(i for i in range(w.ndim) if i != ax); s = np.abs(w).max(axis=red) / 127.0; s[s == 0] = 1.0
        shp = [1] * w.ndim; shp[ax] = -1; q = np.clip(np.round(w / s.reshape(shp)), -127, 127).astype(np.int8)
        err = float(np.mean((q * s.reshape(shp) - w) ** 2))
        if best is None or err < best[0]: best = (err, q, s.astype(np.float32), ax)
    return best[1:]
def to_int8(fp32_path, out_path):  # step 31 recipe with no tensor kept fp16 (what the shipped student used)
    base = onnx.load(fp32_path); g = base.graph
    W = {i.name: numpy_helper.to_array(i) for i in g.initializer if i.data_type == TensorProto.FLOAT}
    cands = {n for n, w in W.items() if w.ndim >= 2 and w.size >= 1024}; big1d = {n for n, w in W.items() if n not in cands and w.size >= 1024}
    inits, pre = [], []
    for init in g.initializer:
        n = init.name
        if n in cands:
            q, s, ax = q8(W[n])
            inits += [numpy_helper.from_array(q, n + "__q"), numpy_helper.from_array(s, n + "__s"), numpy_helper.from_array(np.zeros(len(s), np.int8), n + "__z")]
            pre.append(helper.make_node("DequantizeLinear", [n + "__q", n + "__s", n + "__z"], [n], axis=ax, name=n + "__dq"))
        elif n in big1d:
            inits.append(numpy_helper.from_array(W[n].astype(np.float16), n + "__fp16")); pre.append(helper.make_node("Cast", [n + "__fp16"], [n], to=TensorProto.FLOAT, name=n + "__cast"))
        else: inits.append(init)
    del g.initializer[:]; g.initializer.extend(inits); nodes = pre + list(g.node); del g.node[:]; g.node.extend(nodes)
    onnx.checker.check_model(base); onnx.save(base, out_path)
def export(branch_file, name):
    st = load_student().eval(); br = Branch.load(branch_file).eval(); m = Combined(st, br).eval()
    fp = f"{OUT}/{name}_fp32.onnx"; i8 = f"{OUT}/{name}_int8.onnx"
    torch.onnx.export(m, torch.randn(1, 3, 224, 224), fp, input_names=["pixels"], output_names=["embedding", "kind"],
                      dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}, "kind": {0: "batch"}}, opset_version=17, dynamo=False)
    to_int8(fp, i8); return fp, i8, m
so = ort.SessionOptions(); so.intra_op_num_threads = 2
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1); STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
TF = T.Compose([T.Resize(256, T.InterpolationMode.BILINEAR, antialias=True), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
kpaths = [l.strip() for l in open(C + "/kind_eval.txt", encoding="utf-8") if l.strip()]
caches = {}
def cache_rows(name, rows):
    if name not in caches:
        mm = np.load(f"{C}/{name}.npy", mmap_mode="r"); caches[name] = (open(f"{C}/{name}.npy", "rb", buffering=0), mm.offset); del mm
    f, off = caches[name]; u8 = np.empty((len(rows), 256, 256, 3), np.uint8)
    for j, r in enumerate(rows): f.seek(off + int(r) * 196608); f.readinto(u8[j])
    return ((u8[:, 16:240, 16:240].transpose(0, 3, 1, 2).astype(np.float32) / 255 - MEAN) / STD).astype(np.float32)
def file_rows(rows): return np.stack([TF(ImageOps.exif_transpose(Image.open(kpaths[r])).convert("RGB")).numpy() for r in rows])
def run(sess, make, n, bs=32):
    E, K = [], []
    for i in range(0, n, bs):
        e, k = sess.run(None, {"pixels": make(i, min(i + bs, n))}); E.append(e); K.append(k)
    return np.concatenate(E), np.concatenate(K)
def softmax(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
Fd = np.load(H + "/folds.npz"); sp = np.load(H + "/split.npz"); y = Fd["y"]
res = {}
if not os.path.exists(OUT + "/probs.npz"):
    P = np.zeros((len(y), 4))
    for k in range(5):
        fp, i8, _ = export(f"{HB_}/branch_f{k}.pt", f"fold{k}"); sess = ort.InferenceSession(i8, so, providers=["CPUExecutionProvider"])
        idx = np.where(Fd["fold"] == k)[0]; src, row = Fd["src"][idx], Fd["row"][idx]
        def mk(i0, i1):
            parts = []; s_, r_ = src[i0:i1], row[i0:i1]
            out = np.empty((i1 - i0, 3, 224, 224), np.float32)
            if (s_ == 0).any(): out[s_ == 0] = cache_rows("adopt", r_[s_ == 0])
            if (s_ == 1).any(): out[s_ == 1] = file_rows(r_[s_ == 1])
            return out
        _, K = run(sess, mk, len(idx)); P[idx] = softmax(K); log(f"fold {k}: {len(idx)} pictures done"); del sess
        os.remove(fp); os.remove(i8)
    fp, i8, m = export(f"{HB_}/branch_f-1.pt", "student_kind"); sess = ort.InferenceSession(i8, so, providers=["CPUExecutionProvider"])
    log(f"final file {i8}: {os.path.getsize(i8):,} bytes")
    Eho, Kho = run(sess, lambda i0, i1: cache_rows("adopt", sp["i_ho"][i0:i1]), 6000); log("held-out real done")
    Epw, Kpw = run(sess, lambda i0, i1: cache_rows("paw", sp["i_paw"][i0:i1]), 3000); log("Pawpularity done")
    Eai, Kai = run(sess, lambda i0, i1: file_rows(Fd["ai_rows"][i0:i1]), len(Fd["ai_rows"]))
    # fp32 file on the same held-out photos: how much int8 moves the kind probabilities
    s32 = ort.InferenceSession(fp, so, providers=["CPUExecutionProvider"]); _, K32 = run(s32, lambda i0, i1: cache_rows("adopt", sp["i_ho"][i0:i1]), 1000)
    np.savez(OUT + "/probs.npz", P=P, Pho=softmax(Kho), Ppw=softmax(Kpw), Pai=softmax(Kai), Eho=Eho, Epw=Epw, P32=softmax(K32))
Z = np.load(OUT + "/probs.npz"); P, Pho, Ppw, Pai = Z["P"], Z["Pho"], Z["Ppw"], Z["Pai"]
i8 = OUT + "/student_kind_int8.onnx"
# 1. the embedding output must be the shipped student's numbers (so every score stays as measured in step 31)
old = np.load(D + "/extra_emb/stu_tinyvit5m_int8/real_heldout_6000.npy"); c = (old * Z["Eho"]).sum(1) / np.linalg.norm(old, axis=1) / np.linalg.norm(Z["Eho"], axis=1)
log(f"embedding vs the 6.2 MB student file: max abs diff {np.abs(old - Z['Eho']).max():.2e}, min cos {c.min():.6f}")
flag = lambda p, mp: (p.argmax(1) != 0) & (p.max(1) >= mp)
TARGET = 0.0063  # shipped DINOv2 app: share of the 6,000 held-out listing photos that got a wrong-photo warning (step 29)
ph = json.load(open(M + "/app/models/pet_head.json")); raw = np.fromfile(M + "/app/models/pet_head.bin", dtype=np.uint8)
R_, C_ = ph["layout"]["weight_int8"]; HW = raw[:R_ * C_].view(np.int8).reshape(R_, C_).astype(np.float32) * raw[R_ * C_:R_ * C_ + 4 * R_].view(np.float32)[:, None]
HBias = raw[R_ * C_ + 4 * R_:R_ * C_ + 8 * R_].view(np.float32)
def nopet(E_):  # the "no cat or dog found" check (step 20) on the embedding output
    z = E_.astype(np.float32) @ HW.T + HBias; bb = np.maximum(z[:, ph["dog_classes"]].max(1), z[:, ph["cat_classes"]].max(1)); return (z > bb[:, None]).sum(1) >= ph["top_k"]
ED = D + "/extra_emb/stu_tinyvit5m_int8"; classes = ["real_pet", "fake_pet", "other_animal", "no_animal"]
def cached(c):
    z = np.load(f"{ED}/{c}.npz"); pos = {f: i for i, f in enumerate(z["files"])}; return z["E"][[pos[f] for f in np.load(H + f"/files_{c}.npy")]]
Ek = np.concatenate([np.load(ED + "/real_train_4000.npy")] + [cached(c) for c in classes[1:]]); Eai = cached("ai_pet")
# 1. the embedding output must be the shipped student's numbers (so every score stays as measured in step 31)
old = np.load(ED + "/real_heldout_6000.npy"); c = (old * Z["Eho"]).sum(1) / np.linalg.norm(old, axis=1) / np.linalg.norm(Z["Eho"], axis=1)
log(f"embedding vs the 6.2 MB student file: max abs diff {np.abs(old - Z['Eho']).max():.2e}, min cos {c.min():.6f}")
# 2. step-29 MLP on the 768 numbers, same folds (out-of-fold) + final head with int8 layer 1 exactly as scorer.js
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
Xk = Ek.astype(np.float64); make = lambda: MLPClassifier((128,), alpha=0.03, max_iter=300, early_stopping=True, random_state=0)
P2 = np.zeros_like(P)
for k in range(5):
    tr, va = Fd["fold"] != k, Fd["fold"] == k; sc = StandardScaler().fit(Xk[tr]); P2[va] = make().fit(sc.transform(Xk[tr]), y[tr]).predict_proba(sc.transform(Xk[va]))
sc = StandardScaler().fit(Xk); mlp = make().fit(sc.transform(Xk), y)
W1 = mlp.coefs_[0] / sc.scale_[:, None]; b1 = mlp.intercepts_[0] - (sc.mean_ / sc.scale_) @ mlp.coefs_[0]
s1 = np.abs(W1).max(0) / 127; s1[s1 == 0] = 1; q1 = np.clip(np.round(W1 / s1), -127, 127).astype(np.int8)
r6 = lambda a_: np.array([float(f"{v:.6g}") for v in np.ravel(a_)]).reshape(np.shape(a_))  # the exact numbers the JSON carries
s1, b1, W2, B2 = r6(s1), r6(b1), r6(mlp.coefs_[1]), r6(mlp.intercepts_[1])
def mlp_js(E_): return softmax(np.maximum(E_.astype(np.float64) @ (q1 * s1) + b1, 0) @ W2 + B2)
Qho, Qpw, Qai = mlp_js(Z["Eho"]), mlp_js(Z["Epw"]), mlp_js(Eai)
acc = {wt: float(((wt * P + (1 - wt) * P2).argmax(1) == y).mean()) for wt in np.round(np.arange(0.3, 1.01, 0.1), 1)}
w = max(acc, key=lambda k: (acc[k], k)); log("out-of-fold accuracy by branch weight: " + ", ".join(f"{k}: {v:.2%}" for k, v in acc.items()) + f" -> w = {w}")
mix = lambda a_, b_: w * a_ + (1 - w) * b_
Pc, Pc_ho, Pc_pw, Pc_ai = mix(P, P2), mix(Pho, Qho), mix(Ppw, Qpw), mix(Pai, Qai)
nho, npw, npk = nopet(Z["Eho"]), nopet(Z["Epw"]), nopet(Ek)
min_p = next((t for t in np.arange(0.4, 0.996, 0.005) if (flag(Pc_ho, t) | nho).mean() <= TARGET), 0.995)
d32 = np.abs(mix(Z["P32"], Qho[:1000]) - Pc_ho[:1000]).max(); ch = int((flag(mix(Z["P32"], Qho[:1000]), min_p) != flag(Pc_ho[:1000], min_p)).sum())
log(f"int8 vs fp32 branch (1,000 held-out photos): max probability difference {d32:.4f}, warning changes {ch}")
wk = flag(Pc, min_p)
res = {"branch_weight": w, "min_p": round(float(min_p), 3), "accuracy_oof": round(acc[w], 3),
       "alone": {c_: round(float(wk[y == i].mean()), 3) for i, c_ in enumerate(classes) if i},
       "union": {c_: round(float((wk | npk)[y == i].mean()), 3) for i, c_ in enumerate(classes) if i},
       "real_warned_heldout": round(float(flag(Pc_ho, min_p).mean()), 4), "paw_warned": round(float(flag(Pc_pw, min_p).mean()), 4),
       "union_real_heldout": round(float((flag(Pc_ho, min_p) | nho).mean()), 4), "union_paw": round(float((flag(Pc_pw, min_p) | npw).mean()), 4),
       "ai_warned": round(float(flag(Pc_ai, min_p).mean()), 3), "int8_bytes": os.path.getsize(i8)}
log("kind check alone (out-of-fold): " + ", ".join(f"{c_} {v:.0%}" for c_, v in res["alone"].items()) + f" | min_p {min_p:.3f}")
log("app warning (no-cat-or-dog OR kind): " + ", ".join(f"{c_} {v:.0%}" for c_, v in res["union"].items())
    + f" | real listing photos wrongly warned {res['union_real_heldout']:.2%}, Pawpularity {res['union_paw']:.2%} | AI-made pets {res['ai_warned']:.0%}")
# 3. the 42 non-pet images of step 31 (Windows wallpapers + simple fakes)
wall = sorted({f for f in glob.glob(r"C:\Windows\Web\**\*.jpg", recursive=True)} | set(glob.glob(r"C:\Windows\Web\**\*.png", recursive=True)))
rng = np.random.default_rng(0)
synth = {"grey": Image.new("RGB", (400, 300), (128, 128, 128)), "white": Image.new("RGB", (400, 300), "white"), "black": Image.new("RGB", (400, 300), "black"),
         "noise": Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))}
txt = Image.new("RGB", (400, 300), "white"); dr = ImageDraw.Draw(txt)
for yy in range(10, 290, 18): dr.text((10, yy), "Donate now! Bank transfer to account details below. Thank you", fill="black")
synth["text poster"] = txt; grad = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (300, 1)); synth["gradient"] = Image.fromarray(np.stack([grad, grad[:, ::-1], grad], 2))
nonpet = [Image.open(f).convert("RGB") for f in wall] + [im.convert("RGB") for im in synth.values()]
sess = ort.InferenceSession(i8, so, providers=["CPUExecutionProvider"])
outs = [sess.run(None, {"pixels": TF(im).numpy()[None]}) for im in nonpet]; NE = np.concatenate([o[0] for o in outs]); NK = softmax(np.concatenate([o[1] for o in outs]))
grey = np.array([float(np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), np.float32).std()) for im in nonpet])
c1 = nopet(NE) | (grey < ph["blank_std_below"]); c2 = c1 | flag(mix(NK, mlp_js(NE)), min_p)
res["nonpet_caught_petcheck"], res["nonpet_caught_union"], res["nonpet_total"] = int(c1.sum()), int(c2.sum()), len(nonpet)
log(f"42 non-pet images: no-cat-or-dog check alone {c1.sum()}/{len(nonpet)}, with the kind check {c2.sum()}/{len(nonpet)} (DINOv2 today: 42/42)")
json.dump(res, open(OUT + "/kind_eval.json", "w"), indent=1)
# 4. photo_checks.json for this model: dark + blur from step 29 on the student's numbers, kind = model output mixed with the MLP
import base64
pc = json.load(open(D + "/distill/tinyvit5m/photo_checks.json"))
pc["image_model"] = "tinyvit5m_kind_int8"
pc["kind"] = {"classes": classes, "from_model": "kind", "model_weight": w,
              "mlp": {"hidden": int(W1.shape[1]), "w1_int8_b64": base64.b64encode(q1.tobytes()).decode(), "w1_scale": s1.tolist(),
                      "b1": b1.tolist(), "w2": W2.tolist(), "b2": B2.tolist(), "layout": "w1 int8 row-major [768][hidden]; h = relu(x . w1 * w1_scale + b1); z = h . w2 + b2"},
              "min_p": res["min_p"], "how": "p = model_weight * softmax(model output 'kind') + (1 - model_weight) * softmax(mlp(embedding)); warn if argmax is not real_pet and max p >= min_p",
              "cv": {"accuracy": res["accuracy_oof"], "head": "model branch (step 32) + MLP", "warned": res["alone"],
                     "real_warned_heldout": res["real_warned_heldout"], "paw_warned": res["paw_warned"],
                     "with_no_pet_check": {"real_heldout": res["union_real_heldout"], "paw": res["union_paw"], **res["union"]}, "ai_warned": res["ai_warned"]}}
json.dump(pc, open(OUT + "/photo_checks.json", "w"), separators=(",", ":")); log(f"wrote {OUT}/photo_checks.json")
# 5. reference answers for tools/js_check/kind_check.mjs (embedding + model logits -> app probabilities)
rs = np.random.default_rng(0); ih = rs.choice(6000, 100, replace=False); ik = np.concatenate([np.where(y == i)[0][:n] for i, n in ((1, 100), (2, 50), (3, 50))])
Ev = np.concatenate([Z["Eho"][ih], Ek[ik]]).astype(np.float64); Lv = np.log(np.clip(np.concatenate([Pho[ih], P[ik]]), 1e-12, 1))
Ev, Lv = Ev.round(7), Lv.round(9); pv = w * softmax(Lv) + (1 - w) * mlp_js(Ev)
os.makedirs(D + "/js_check", exist_ok=True)
json.dump({"emb": Ev.round(7).tolist(), "logits": Lv.round(9).tolist(), "p": pv.tolist(), "min_p": res["min_p"]}, open(OUT + "/kind_vectors.json", "w"))
log("ALL DONE")
