"""Step 12c: small ONNX versions of the MobileCLIP2-S0 image encoder (replaces 12b, whose fp16 converter hung).
1) fp16 weight-only: big weights stored as float16 + a Cast back to float32. Half the file size, math stays fp32,
   ONNX Runtime folds the Casts when the session loads, so speed is unchanged.
2) int8 static QDQ: weights int8 per-channel, activations uint8, calibrated on real adoption photos in small batches
   (CalibMaxIntermediateOutputs keeps calibration RAM low).
Every version is compared with the fp32 model on 200 photos (cosine of the embeddings)."""
import os, sys, glob, time
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
from onnxruntime.quantization import (quantize_static, QuantType, QuantFormat, CalibrationDataReader,
                                      CalibrationMethod)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
import open_clip

T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
M = _MAIN + "/app/models"
fp32 = M + r"\mclip2s0_image_fp32.onnx"
# must match extraction: pretrained cfg = mean 0 / std 1, bilinear (pretrained=None would give OpenAI-CLIP mean/std)
_m, _, pre = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b"); del _m
log("preprocess:", pre)
files = sorted(glob.glob(_MAIN + "/data/raw/petfinder-adoption-prediction/train_images/*.jpg"))
load = lambda fs: np.stack([pre(Image.open(f).convert("RGB")).numpy() for f in fs])
x_eval, x_cal = load(files[:200]), load(files[1000:1160])
log("photos loaded", x_eval.shape, x_cal.shape)
so = ort.SessionOptions(); so.intra_op_num_threads = 2


def run(path, x):
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"pixels": x[i:i + 20]})[0] for i in range(0, len(x), 20)])


ref = run(fp32, x_eval)
results = []


def check(name, path):
    try:
        t = time.time(); out = run(path, x_eval); ms = (time.time() - t) * 1000 / len(x_eval)
        cos = (out * ref).sum(1) / np.linalg.norm(out, axis=1) / np.linalg.norm(ref, axis=1)
        results.append((name, os.path.getsize(path) / 1e6, cos.min(), cos.mean(), ms))
        log(f"{name}: size {os.path.getsize(path) / 1e6:.1f} MB, min cos {cos.min():.4f}, mean cos {cos.mean():.4f}, {ms:.1f} ms/photo")
    except Exception as e:
        results.append((name, os.path.getsize(path) / 1e6, np.nan, np.nan, np.nan))
        log(name, "failed:", str(e)[:300])


check("fp32", fp32)

# ---- 1) fp16 weight-only ----
m = onnx.load(fp32)
g = m.graph
inits, casts, n16 = [], [], 0
for init in g.initializer:
    if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 1024:
        h = numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float16), init.name + "__fp16")
        inits.append(h)
        casts.append(helper.make_node("Cast", [h.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
        n16 += 1
    else:
        inits.append(init)
del g.initializer[:]; g.initializer.extend(inits)
nodes = casts + list(g.node); del g.node[:]; g.node.extend(nodes)
onnx.checker.check_model(m)
p16 = M + r"\mclip2s0_image_fp16.onnx"
onnx.save(m, p16)
del m, g, inits, casts, nodes
log(f"fp16 weight-only saved ({n16} weight tensors halved)")
check("fp16 weight-only", p16)

# ---- 2) int8 static QDQ ----
class Reader(CalibrationDataReader):
    def __init__(self, x, bs=4):
        self.it = iter([{"pixels": x[i:i + bs]} for i in range(0, len(x), bs)])

    def get_next(self):
        return next(self.it, None)


prep = M + r"\_prep.onnx"
quant_pre_process(fp32, prep)
log("pre-process done")
p8 = M + r"\mclip2s0_image_int8_static.onnx"
quantize_static(prep, p8, Reader(x_cal), quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                # MinMax only keeps per-tensor min/max scalars, so RAM stays small. Do NOT set
                # CalibMaxIntermediateOutputs: in onnxruntime 1.32 it discards (not merges) the collected batches.
                extra_options={"CalibMovingAverage": True})
os.remove(prep)
log("int8 static saved")
check("int8 static (MinMax)", p8)  # result: cos ~0.24 -> broken (activation outliers); kept only as evidence

# ---- 3) int8 weight-only: big weights stored int8 (symmetric, one scale per output channel) + DequantizeLinear.
#      Activations and maths stay fp32, so accuracy loss is only the weight rounding. ----
m = onnx.load(fp32)
g = m.graph
inits, dqs, n8 = [], [], 0
for init in g.initializer:
    a = numpy_helper.to_array(init) if init.data_type == TensorProto.FLOAT else None
    if a is not None and a.ndim >= 2 and a.size >= 1024:
        best = None
        for ax in ([0, 1] if a.ndim == 2 else [0]):  # 2-D (MatMul) weights: pick the axis with lower rounding error
            red = tuple(i for i in range(a.ndim) if i != ax)
            s = np.abs(a).max(axis=red) / 127.0
            s[s == 0] = 1.0
            shp = [1] * a.ndim; shp[ax] = -1
            q = np.clip(np.round(a / s.reshape(shp)), -127, 127).astype(np.int8)
            err = float(np.mean((q * s.reshape(shp) - a) ** 2))
            if best is None or err < best[0]:
                best = (err, ax, q, s)
        _, ax, q, s = best
        qi = numpy_helper.from_array(q, init.name + "__q")
        si = numpy_helper.from_array(s.astype(np.float32), init.name + "__s")
        zi = numpy_helper.from_array(np.zeros(len(s), np.int8), init.name + "__z")
        inits += [qi, si, zi]
        dqs.append(helper.make_node("DequantizeLinear", [qi.name, si.name, zi.name], [init.name], axis=ax,
                                    name=init.name + "__dq"))
        n8 += 1
    else:
        inits.append(init)
del g.initializer[:]; g.initializer.extend(inits)
nodes = dqs + list(g.node); del g.node[:]; g.node.extend(nodes)
onnx.checker.check_model(m)
pw = M + r"\mclip2s0_image_int8_weightonly.onnx"
onnx.save(m, pw)
del m, g, inits, dqs, nodes
log(f"int8 weight-only saved ({n8} weight tensors)")
check("int8 weight-only", pw)

print(f"\n{'version':<24} {'size MB':>8} {'min cos':>8} {'mean cos':>9} {'ms/photo':>9}")
for r in results:
    print(f"{r[0]:<24} {r[1]:>8.1f} {r[2]:>8.4f} {r[3]:>9.4f} {r[4]:>9.1f}")
log("done")
