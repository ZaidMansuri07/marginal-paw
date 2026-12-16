"""Reference answers for the phone benchmark: Python embeddings + Pawpularity scores for 3 photos.
LOCAL TEST ONLY: photos/ holds 3 competition photos and must never be committed or published."""
import os, sys, json, glob, shutil, importlib
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root
MAIN = _MAIN
sys.path.insert(0, MAIN + r"\notebook")
s15 = importlib.import_module("15_screen_open_backbones")
tf = s15.TF["dinov2_s"]
files = sorted(glob.glob(MAIN + r"\data\raw\petfinder-adoption-prediction\train_images\*.jpg"))
pick = [files[7], files[3001], files[9050]]
r = np.load(MAIN + r"\data\dinov2_s_ridge_clean.npz")
sess = {k: ort.InferenceSession(MAIN + rf"\app\models\dinov2_s_image_{k}.onnx", providers=["CPUExecutionProvider"])
        for k in ("fp32", "int8_mixed")}
out = {"coef": r["coef"].astype(float).round(8).tolist(), "intercept": float(r["intercept"]), "photos": []}
for i, f in enumerate(pick):
    name = f"p{i}.jpg"
    shutil.copy(f, os.path.join(HERE, "photos", name))
    img = Image.open(f).convert("RGB")
    x = tf(img).numpy()[None]
    e32 = sess["fp32"].run(None, {"pixels": x})[0][0]
    e8 = sess["int8_mixed"].run(None, {"pixels": x})[0][0]
    out["photos"].append({"file": "photos/" + name, "size": img.size, "emb_fp32": e32.round(6).tolist(),
                          "emb_int8": e8.round(6).tolist(), "score_fp32": float(e32 @ r["coef"] + r["intercept"]),
                          "score_int8": float(e8 @ r["coef"] + r["intercept"])})
    print(name, img.size, f"score fp32 {out['photos'][-1]['score_fp32']:.2f}  int8 {out['photos'][-1]['score_int8']:.2f}")
json.dump(out, open(os.path.join(HERE, "refs.json"), "w"))
shutil.copy(MAIN + r"\app\models\dinov2_s_image_int8_mixed.onnx", os.path.join(HERE, "model.onnx"))
print("refs.json + model.onnx written")
