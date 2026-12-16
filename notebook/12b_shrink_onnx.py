"""Step 12b: make a working small ONNX version of the MobileCLIP2-S0 image encoder.
Tries: fp16 (keeping Cast nodes in fp32), int8 dynamic on MatMul only, int8 static QDQ calibrated on real photos.
Each is compared with the fp32 model on 200 held-out photos (cosine similarity of embeddings)."""
import os, glob, time
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (quantize_dynamic, quantize_static, QuantType, QuantFormat,
                                      CalibrationDataReader, CalibrationMethod)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxconverter_common import float16
from PIL import Image
import open_clip

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
M = _MAIN + "/app/models"
fp32 = M + r"\mclip2s0_image_fp32.onnx"
_, _, pre = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained=None)
files = sorted(glob.glob(_MAIN + "/data/raw/petfinder-adoption-prediction/train_images/*.jpg"))
load = lambda fs: np.stack([pre(Image.open(f).convert("RGB")).numpy() for f in fs])
x_eval, x_cal = load(files[:200]), load(files[1000:1300])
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
    except Exception as e:
        results.append((name, os.path.getsize(path) / 1e6, np.nan, np.nan, np.nan))
        print(name, "failed:", str(e)[:200], flush=True)


check("fp32", fp32)

# fp16: keep Cast (and a few sensitive ops) in fp32 so types stay consistent
p = M + r"\mclip2s0_image_fp16.onnx"
onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True,
          op_block_list=float16.DEFAULT_OP_BLOCK_LIST + ["Cast", "ReduceMean", "Pow", "Sqrt", "ReduceL2", "Div"]), p)
check("fp16", p)

# int8 dynamic, MatMul/Gemm only (convolutions stay fp32)
p = M + r"\mclip2s0_image_int8_matmul.onnx"
quantize_dynamic(fp32, p, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
check("int8 dyn MatMul only", p)


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter([{"pixels": x[i:i + 1]} for i in range(len(x))])

    def get_next(self):
        return next(self.it, None)


prep = M + r"\_prep.onnx"
quant_pre_process(fp32, prep)
for method in (CalibrationMethod.MinMax, CalibrationMethod.Percentile):
    p = M + rf"\mclip2s0_image_int8_static_{method.name.lower()}.onnx"
    extra = {"CalibMovingAverage": True} if method == CalibrationMethod.MinMax else {"CalibPercentile": 99.99}
    quantize_static(prep, p, Reader(x_cal), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method, extra_options=extra)
    check(f"int8 static {method.name}", p)
os.remove(prep)

print(f"\n{'version':<24} {'size MB':>8} {'min cos':>8} {'mean cos':>9} {'ms/photo':>9}")
for r in results:
    print(f"{r[0]:<24} {r[1]:>8.1f} {r[2]:>8.4f} {r[3]:>9.4f} {r[4]:>9.1f}")
