"""Step 12: export the MobileCLIP2-S0 image encoder to ONNX for the browser, make smaller versions,
and check they give the same embeddings as PyTorch on real photos."""
import os, glob, time
import numpy as np
import torch
import open_clip
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxconverter_common import float16
from PIL import Image
from timm.utils.model import reparameterize_model

import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
OUT = _MAIN + "/app/models"
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(2)

model, _, pre = open_clip.create_model_and_transforms("MobileCLIP2-S0", pretrained="dfndr2b")
model = reparameterize_model(model.eval())


class ImageEncoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.encode_image(x)
        return f / f.norm(dim=-1, keepdim=True)


enc = ImageEncoder(model).eval()
fp32 = OUT + r"\mclip2s0_image_fp32.onnx"
torch.onnx.export(enc, torch.randn(1, 3, 256, 256), fp32, input_names=["pixels"], output_names=["embedding"],
                  dynamic_axes={"pixels": {0: "batch"}, "embedding": {0: "batch"}}, opset_version=17, dynamo=False)

fp16 = OUT + r"\mclip2s0_image_fp16.onnx"
onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True), fp16)
int8 = OUT + r"\mclip2s0_image_int8.onnx"
quantize_dynamic(fp32, int8, weight_type=QuantType.QUInt8)

# compare on 200 real adoption photos
files = sorted(glob.glob(_MAIN + "/data/raw/petfinder-adoption-prediction/train_images/*.jpg"))[:200]
x = torch.stack([pre(Image.open(f).convert("RGB")) for f in files])
with torch.no_grad():
    ref = enc(x).numpy()
print(f"{'version':<8} {'size MB':>8} {'min cos':>8} {'mean cos':>9} {'ms/photo':>9}")
for name, path in [("fp32", fp32), ("fp16", fp16), ("int8", int8)]:
    try:
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        t = time.time()
        out = np.concatenate([s.run(None, {"pixels": x[i:i + 20].numpy()})[0] for i in range(0, 200, 20)])
        ms = (time.time() - t) * 1000 / 200
        cos = (out * ref).sum(1) / np.linalg.norm(out, axis=1)
        print(f"{name:<8} {os.path.getsize(path) / 1e6:>8.1f} {cos.min():>8.4f} {cos.mean():>9.4f} {ms:>9.1f}")
    except Exception as e:
        print(f"{name:<8} {os.path.getsize(path) / 1e6:>8.1f}  failed to run: {e}")
