"""Step 12d: mixed int8/fp16 weight-only ONNX for MobileCLIP2-S0.
Plain int8 weight-only gave mean cos 0.975 vs fp32 (12c). Here we find which weight tensors are most sensitive
(quantize one tensor at a time, measure the embedding change on 64 photos), keep the top-k in fp16 and the rest
in int8, and pick the smallest file with mean cos >= 0.995 on 200 held-out photos."""
import os, time, glob
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from PIL import Image
import open_clip

T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
M = _MAIN + "/app/models"
fp32 = M + r"\mclip2s0_image_fp32.onnx"
_m, _, pre = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b"); del _m
files = sorted(glob.glob(_MAIN + "/data/raw/petfinder-adoption-prediction/train_images/*.jpg"))
load = lambda fs: np.stack([pre(Image.open(f).convert("RGB")).numpy() for f in fs])
x_scan, x_eval = load(files[2000:2064]), load(files[:200])  # scan photos are separate from the final check photos
so = ort.SessionOptions(); so.intra_op_num_threads = 4


def run(model_bytes_or_path, x):
    s = ort.InferenceSession(model_bytes_or_path, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"pixels": x[i:i + 32]})[0] for i in range(0, len(x), 32)])


def cos(a, b):
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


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
            pre_nodes.append(helper.make_node("DequantizeLinear", [n + "__q", n + "__s", n + "__z"], [n], axis=ax,
                                              name=n + "__dq"))
        elif n in fp16_names:
            inits.append(numpy_helper.from_array(W[n].astype(np.float16), n + "__fp16"))
            pre_nodes.append(helper.make_node("Cast", [n + "__fp16"], [n], to=TensorProto.FLOAT, name=n + "__cast"))
        else:
            inits.append(init)
    del g.initializer[:]; g.initializer.extend(inits)
    nodes = pre_nodes + list(g.node); del g.node[:]; g.node.extend(nodes)
    return m


ref_scan, ref_eval = run(fp32, x_scan), run(fp32, x_eval)
log(f"{len(cands)} candidate weight tensors; scanning sensitivity")
sens = []
for k, n in enumerate(cands):
    c = cos(run(build({n}, set()).SerializeToString(), x_scan), ref_scan)
    sens.append((1 - c.mean(), n, W[n].size))
    if k % 20 == 0:
        log(f"  {k}/{len(cands)}")
sens.sort(reverse=True)
log("most sensitive tensors (1 - mean cos, name, params):")
for d, n, sz in sens[:15]:
    print(f"   {d:.5f}  {n}  {sz}", flush=True)

best = None
for k in (0, 2, 4, 6, 8, 12, 16, 24):
    keep = {n for _, n, _ in sens[:k]}
    m = build(set(cands) - keep, keep | set(big1d))
    b = m.SerializeToString()
    c = cos(run(b, x_eval), ref_eval)
    log(f"top-{k:<2} sensitive kept fp16: size {len(b) / 1e6:5.1f} MB, min cos {c.min():.4f}, mean cos {c.mean():.4f}")
    if best is None and c.mean() >= 0.995:
        best = (k, m, len(b) / 1e6, c.min(), c.mean())
if best:
    k, m, sz, mn, mu = best
    onnx.checker.check_model(m)
    p = M + r"\mclip2s0_image_int8_mixed.onnx"
    onnx.save(m, p)
    t = time.time(); run(p, x_eval); ms = (time.time() - t) * 1000 / len(x_eval)
    log(f"SAVED {p}: top-{k} fp16, {os.path.getsize(p) / 1e6:.1f} MB, min cos {mn:.4f}, mean cos {mu:.4f}, {ms:.1f} ms/photo (4 threads)")
else:
    log("no mix reached mean cos 0.995")
