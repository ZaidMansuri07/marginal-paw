"""Step 17: browser files for the licence-safe backbone (env BACKBONE). Same recipe that worked for MobileCLIP
(steps 12c/12d/13): fp32 export -> fp16 weight-only -> int8 weight-only with the most sensitive tensors kept fp16
-> deployed Pawpularity RMSE (ridge trained on PyTorch embeddings, evaluated on embeddings from each ONNX file)."""
import os, sys, glob, time, importlib
import numpy as np
import pandas as pd
import torch
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
s15 = importlib.import_module("15_screen_open_backbones")
K = os.environ.get("BACKBONE", "dinov2_s")
ALPHA = float(os.environ.get("ALPHA", 3000))
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
OUT = _MAIN + "/app/models"
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
torch.set_num_threads(4)
SIZE = 256 if K == "mnv4_m" else 224


class Enc(torch.nn.Module):
    def __init__(self):
        super().__init__()
        if K == "dinov2_s":
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained("facebook/dinov2-small", attn_implementation="eager").eval()
            emb = self.m.embeddings
            n = (SIZE // 14) ** 2
            with torch.no_grad():  # bake the 224px position embedding in as a constant (no runtime resize)
                fixed = emb.interpolate_pos_encoding(torch.zeros(1, n + 1, emb.cls_token.shape[-1]), SIZE, SIZE).clone()
            emb.interpolate_pos_encoding = lambda e, h, w: fixed
        elif K == "tinyclip8m":
            from transformers import CLIPModel
            self.m = CLIPModel.from_pretrained("wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M", attn_implementation="eager").eval()
        else:
            import timm
            self.m = timm.create_model("mobilenetv4_conv_medium.e500_r256_in1k", pretrained=True, num_classes=0).eval()

    def forward(self, x):
        if K == "dinov2_s":
            o = self.m(pixel_values=x)
            return torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1)
        if K == "tinyclip8m":
            e = self.m.visual_projection(self.m.vision_model(pixel_values=x).pooler_output)
            return torch.nn.functional.normalize(e, dim=-1)
        return self.m(x)


enc = Enc().eval()
fp32 = OUT + rf"\{K}_image_fp32.onnx"
torch.onnx.export(enc, torch.randn(1, 3, SIZE, SIZE), fp32, input_names=["pixels"], output_names=["embedding"],
                  dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)
log("exported", fp32, f"{os.path.getsize(fp32) / 1e6:.1f} MB")

files = sorted(glob.glob(D + r"\raw\petfinder-adoption-prediction\train_images\*.jpg"))
load = lambda fs: np.stack([s15.TF[K](Image.open(f).convert("RGB")).numpy() for f in fs])
x_eval, x_scan = load(files[:200]), load(files[2000:2064])
with torch.inference_mode():
    torch_ref = enc(torch.from_numpy(x_eval)).numpy()
so = ort.SessionOptions(); so.intra_op_num_threads = 4


def run(m, x):
    s = ort.InferenceSession(m, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"pixels": x[i:i + 32]})[0] for i in range(0, len(x), 32)])


def cos(a, b):
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


c = cos(run(fp32, x_eval), torch_ref)
log(f"fp32 ONNX vs PyTorch: min cos {c.min():.5f}")

base = onnx.load(fp32)
W = {i.name: numpy_helper.to_array(i) for i in base.graph.initializer if i.data_type == TensorProto.FLOAT}
cands = [n for n, a in W.items() if a.ndim >= 2 and a.size >= 1024]
big1d = [n for n, a in W.items() if n not in cands and a.size >= 1024]


def q8(a):
    best = None
    for ax in ([0, 1] if a.ndim == 2 else [0]):
        red = tuple(i for i in range(a.ndim) if i != ax)
        s = np.abs(a).max(axis=red) / 127.0
        s[s == 0] = 1.0
        shp = [1] * a.ndim; shp[ax] = -1
        q = np.clip(np.round(a / s.reshape(shp)), -127, 127).astype(np.int8)
        err = float(np.mean((q * s.reshape(shp) - a) ** 2))
        if best is None or err < best[0]:
            best = (err, q, s.astype(np.float32), ax)
    return best[1:]


Q = {n: q8(W[n]) for n in cands}


def build(int8_names, fp16_names):
    m = onnx.ModelProto(); m.CopyFrom(base)
    g = m.graph
    inits, pre_nodes = [], []
    for init in g.initializer:
        n = init.name
        if n in int8_names:
            q, s, ax = Q[n]
            inits += [numpy_helper.from_array(q, n + "__q"), numpy_helper.from_array(s, n + "__s"),
                      numpy_helper.from_array(np.zeros(len(s), np.int8), n + "__z")]
            pre_nodes.append(helper.make_node("DequantizeLinear", [n + "__q", n + "__s", n + "__z"], [n], axis=ax, name=n + "__dq"))
        elif n in fp16_names:
            inits.append(numpy_helper.from_array(W[n].astype(np.float16), n + "__fp16"))
            pre_nodes.append(helper.make_node("Cast", [n + "__fp16"], [n], to=TensorProto.FLOAT, name=n + "__cast"))
        else:
            inits.append(init)
    del g.initializer[:]; g.initializer.extend(inits)
    nodes = pre_nodes + list(g.node); del g.node[:]; g.node.extend(nodes)
    return m


ref_eval, ref_scan = run(fp32, x_eval), run(fp32, x_scan)
p16 = OUT + rf"\{K}_image_fp16.onnx"
m = build(set(), set(cands) | set(big1d)); onnx.checker.check_model(m); onnx.save(m, p16)
c = cos(run(p16, x_eval), ref_eval)
log(f"fp16 weight-only: {os.path.getsize(p16) / 1e6:.1f} MB, min cos {c.min():.4f}, mean {c.mean():.4f}")

sens = []
for n in cands:
    sens.append((1 - cos(run(build({n}, set()).SerializeToString(), x_scan), ref_scan).mean(), n))
sens.sort(reverse=True)
log(f"sensitivity scan done ({len(cands)} tensors); top: " + ", ".join(f"{n} {d:.4f}" for d, n in sens[:5]))
chosen = None
for k in (0, 2, 4, 6, 8, 12, 16, 24):
    keep = {n for _, n in sens[:k]}
    m = build(set(cands) - keep, keep | set(big1d))
    b = m.SerializeToString()
    c = cos(run(b, x_eval), ref_eval)
    log(f"int8, top-{k:<2} kept fp16: {len(b) / 1e6:5.1f} MB, min cos {c.min():.4f}, mean cos {c.mean():.4f}")
    if c.mean() >= 0.995:
        chosen = (k, m)
        break
p8 = OUT + rf"\{K}_image_int8_mixed.onnx"
if chosen:
    onnx.checker.check_model(chosen[1]); onnx.save(chosen[1], p8)
    log(f"saved {p8} (top-{chosen[0]} fp16)")

# ---- deployed Pawpularity RMSE on all 9,912 photos ----
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
df = pd.read_csv(D + r"\raw\petfinder-pawpularity-score\train.csv")
y = df["Pawpularity"].values.astype(float); n = len(y)
E = np.load(D + rf"\paw_{K}.npy").astype(np.float32)
B = np.load(D + r"\clip_b32_train.npy").astype(np.float32)
S = B @ B.T; np.fill_diagonal(S, 0)
r, cc = np.where(np.triu(S > 0.95))
_, groups = connected_components(csr_matrix((np.ones(len(r)), (r, cc)), shape=(n, n)), directed=False)
del S, B
folds = list(GroupKFold(5).split(E, y, groups))


def score(Ev):
    oof = np.zeros(n)
    for tr, va in folds:
        oof[va] = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(E[tr], y[tr]).predict(Ev[va])
    return np.sqrt(np.mean((y - oof) ** 2))


log(f"PyTorch embeddings (reference): RMSE {score(E):.3f}")
paths = [f"{D}\\raw\\petfinder-pawpularity-score\\train\\{i}.jpg" for i in df["Id"]]
for p in [p16] + ([p8] if chosen else []):  # fp32 ONNX already checked against PyTorch above (cos ~1)
    s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    t = time.time()
    O = np.concatenate([s.run(None, {"pixels": load(paths[i:i + 32])})[0] for i in range(0, n, 32)])
    cs = cos(O, E)
    log(f"{os.path.basename(p):<32} {os.path.getsize(p) / 1e6:5.1f} MB | cos vs PyTorch min {cs.min():.4f} "
        f"mean {cs.mean():.4f} | deployed RMSE {score(O):.3f} | {time.time() - t:.0f}s")
log("ALL DONE")
