"""Step 20: "no cat or dog found" photo check (Gemini item 2 / weak spot 16).

Idea: Meta also published an ImageNet classifier for this exact backbone (facebook/dinov2-small-imagenet1k-1-layer,
Apache-2.0). Its one linear layer reads CLS + mean patch token = the same 768 numbers our ONNX model already outputs.
So the pet check costs one 1000x768 matrix multiply in JavaScript, no second image model.

Rule (chosen after looking at the photos, see RESULTS.md): a photo passes if ANY dog/cat class (151-293, incl. wild
dog/cat look-alikes) is among the model's top-10 guesses out of 1000. A first try - summed dog+cat probability
< 0.10 - wrongly flagged 1.5% of real listing photos, mostly kittens in cages/boxes ("cage", "carton").
Plus a blank check: grey-level spread (std of a 64x64 grey thumbnail) < 8 -> "photo looks blank or too dark".
Lenient on purpose: the app asks "use it anyway?" and never blocks.

Checks:
  1. the classifier's backbone weights are identical to facebook/dinov2-small (the model we ship)
  2. real listing photos (58k adoption + 9.9k Pawpularity, from saved embeddings) -> how many would be wrongly flagged
  3. dog vs cat from the photo vs the listing's real Type label (a free real-label accuracy number)
  4. non-pet images: Windows wallpapers (local, test only, never shipped) + synthetic blank/noise/text images,
     run through the deployed int8 ONNX file, the same file the browser uses
  5. int8-compressed head (what ships) agrees with the fp32 head
Writes app/models/pet_head.bin + pet_head.json."""
import os, sys, glob, json, time, importlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
s15 = importlib.import_module("15_screen_open_backbones")
import os as _os
_MAIN = _os.environ.get("MARGINAL_PAW_ROOT") or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # repo root
D = _MAIN + "/data"
OUT = _MAIN + "/app/models"
SCRATCH = os.environ.get("SCRATCH", D)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)

DOG = list(range(151, 269))
WILD_DOG = list(range(269, 281))
CAT = list(range(281, 294))
PET = DOG + WILD_DOG + CAT

# ---- 1. weights -------------------------------------------------------------------------------------------
cfg = json.load(open(hf_hub_download("facebook/dinov2-small-imagenet1k-1-layer", "config.json")))
clf = load_file(hf_hub_download("facebook/dinov2-small-imagenet1k-1-layer", "model.safetensors"))
base = load_file(hf_hub_download("facebook/dinov2-small", "model.safetensors"))
W, b = clf["classifier.weight"].astype(np.float32), clf["classifier.bias"].astype(np.float32)
log("classifier", W.shape, b.shape, "| labels e.g.", cfg["id2label"]["151"], "/", cfg["id2label"]["281"])
diff = 0.0
for k, v in base.items():
    k2 = "dinov2." + k if "dinov2." + k in clf else k
    if k2 in clf:
        diff = max(diff, float(np.abs(clf[k2].astype(np.float32) - v.astype(np.float32)).max()))
    elif not k.startswith("pooler"):
        log("  missing in classifier model:", k)
log(f"backbone max weight difference vs shipped dinov2-small: {diff:.2e}  ({'SAME' if diff < 1e-6 else 'DIFFERENT'})")


def probs(E, W=W, b=b):
    z = E @ W.T + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


TOPK = int(os.environ.get("TOPK", 10))


def summarise(E, W=W, b=b):
    z = E @ W.T + b
    best_dog, best_cat = z[:, DOG + WILD_DOG].max(1), z[:, CAT].max(1)
    rank = (z > np.maximum(best_dog, best_cat)[:, None]).sum(1)  # 0 = a dog/cat class is the top guess
    p = probs(E, W, b)
    return rank, best_dog, best_cat, z.argmax(1), p[:, PET].sum(1)


# ---- 2 + 3. real listing photos ----------------------------------------------------------------------------
names, embs = [], []
for f in sorted(glob.glob(D + r"\dinov2_s_adoption_parts\part_*.npy")):
    if f.endswith(".tmp.npy"):
        continue
    embs.append(np.load(f)); names += open(f[:-4] + ".txt").read().split()
E = np.concatenate(embs); assert len(E) == len(names)
rank, dog, cat, top, ppet_sum = summarise(E)
ph = pd.DataFrame({"file": names, "rank": rank, "dog": dog, "cat": cat, "top": top, "psum": ppet_sum})
ph["PetID"] = ph.file.str.rsplit("-", n=1).str[0]
ph["n"] = ph.file.str.rsplit("-", n=1).str[1].str.replace(".jpg", "").astype(int)
paw = np.load(D + r"\paw_dinov2_s.npy")
prank = summarise(paw)[0]
log(f"photos: adoption {len(ph):,}, pawpularity {len(paw):,}")

KS = [1, 3, 5, 10, 20]
rows = []
for k in KS:
    rows.append({"dog/cat must be in top-K": k, "adoption photos flagged %": 100 * (ph["rank"] >= k).mean(),
                 "pawpularity photos flagged %": 100 * (prank >= k).mean(),
                 "pets with ALL photos flagged %": 100 * (ph.groupby("PetID")["rank"].min() >= k).mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
log(f"(old rule, summed P(dog+cat) < 0.10, would flag {100 * (ph.psum < 0.10).mean():.2f}% of listing photos)")

tr = pd.read_csv(D + r"\raw\petfinder-adoption-prediction\train\train.csv", usecols=["PetID", "Type"])
first = ph[ph.n == 1].merge(tr, on="PetID")
guess = np.where(first.dog >= first.cat, 1, 2)  # best dog logit vs best cat logit
acc = (guess == first.Type).mean()
log(f"dog vs cat from the FIRST photo vs listing label: {100 * acc:.1f}% correct on {len(first):,} pets "
    f"(dogs {100 * (guess[first.Type == 1] == 1).mean():.1f}%, cats {100 * (guess[first.Type == 2] == 2).mean():.1f}%)")
GAP = float(os.environ.get("SURE_GAP", 2.0))
sure = (first.dog - first.cat).abs().values >= GAP
log(f"  when the check is sure (logit gap >= {GAP}): {100 * sure.mean():.1f}% of pets, {100 * (guess[sure] == first.Type.values[sure]).mean():.1f}% correct"
    " -> app pre-fills dog/cat only then, otherwise asks")

low = ph.nlargest(16, "rank")
sheet = Image.new("RGB", (4 * 160, 4 * 160), "white")
for i, f in enumerate(low.file):
    im = Image.open(D + r"\raw\petfinder-adoption-prediction\train_images\\" + f).convert("RGB")
    im.thumbnail((156, 156)); sheet.paste(im, ((i % 4) * 160, (i // 4) * 160))
sheet.save(SCRATCH + r"\pet_check_lowest16.jpg")
log("lowest 16 listing photos saved for a look:", SCRATCH + r"\pet_check_lowest16.jpg")
print("   their top ImageNet labels:", [cfg["id2label"][str(i)].split(",")[0] for i in low.top])

# ---- 4. non-pet images through the deployed int8 ONNX ------------------------------------------------------
sess_opts = ort.SessionOptions(); sess_opts.intra_op_num_threads = 4
sess_opts.add_session_config_entry("session.disable_quant_qdq", "1")
sess = ort.InferenceSession(OUT + r"\dinov2_s_image_int8_mixed.onnx", sess_opts, providers=["CPUExecutionProvider"])
embed = lambda im: sess.run(None, {"pixels": s15.TF["dinov2_s"](im.convert("RGB")).numpy()[None]})[0]

wall = sorted({f for f in glob.glob(r"C:\Windows\Web\**\*.jpg", recursive=True)} | set(glob.glob(r"C:\Windows\Web\**\*.png", recursive=True)))
rng = np.random.default_rng(0)
synth = {"grey": Image.new("RGB", (400, 300), (128, 128, 128)), "white": Image.new("RGB", (400, 300), "white"),
         "black": Image.new("RGB", (400, 300), "black"),
         "noise": Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))}
txt = Image.new("RGB", (400, 300), "white"); dr = ImageDraw.Draw(txt)
for y in range(10, 290, 18):
    dr.text((10, y), "Donate now! Bank transfer to account details below. Thank you", fill="black")
synth["text poster"] = txt
grad = np.tile(np.linspace(0, 255, 400, dtype=np.uint8), (300, 1)); synth["gradient"] = Image.fromarray(np.stack([grad, grad[:, ::-1], grad], 2))
nonpet = [(os.path.relpath(f, r"C:\Windows\Web"), Image.open(f)) for f in wall] + list(synth.items())
NE = np.concatenate([embed(im) for _, im in nonpet])
nrank, _, _, ntop, _ = summarise(NE)
blank = lambda im: float(np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), np.float32).std())
nstd = np.array([blank(im) for _, im in nonpet])
nflag = (nrank >= TOPK) | (nstd < 8)
res = pd.DataFrame({"image": [n for n, _ in nonpet], "dog/cat rank": nrank, "grey spread": nstd.round(1), "flagged": nflag,
                    "top label": [cfg["id2label"][str(i)].split(",")[0] for i in ntop]})
print(res.to_string(index=False))
sheet = Image.new("RGB", (8 * 120, ((len(wall) + 7) // 8) * 120), "white")
for i, f in enumerate(wall):
    im = Image.open(f).convert("RGB"); im.thumbnail((116, 116)); sheet.paste(im, ((i % 8) * 120, (i // 8) * 120))
sheet.save(SCRATCH + r"\pet_check_wallpapers.jpg")
lstd = np.array([blank(Image.open(D + r"\raw\petfinder-adoption-prediction\train_images\\" + n)) for n in names[::20]])
log(f"blank check: min grey spread on {len(lstd):,} listing photos {lstd.min():.1f}; flagged {100 * (lstd < 8).mean():.2f}%")
log(f"FINAL RULE (top-{TOPK} + blank): non-pet caught {100 * nflag.mean():.1f}% ({nflag.sum()}/{len(nflag)}) | "
    f"real listing photos flagged {100 * (ph['rank'] >= TOPK).mean():.2f}% (adoption), {100 * (prank >= TOPK).mean():.2f}% (pawpularity)")

# ---- 5. int8 head (ships) vs fp32 head ---------------------------------------------------------------------
scale = np.abs(W).max(1) / 127.0
Wq = np.clip(np.round(W / scale[:, None]), -127, 127).astype(np.int8)
Wd = Wq.astype(np.float32) * scale[:, None]
rq, dq, cq = summarise(E, Wd)[:3]
log(f"int8 head vs fp32: pass/flag decision differs on {((rq >= TOPK) != (ph['rank'] >= TOPK)).sum()} of {len(E):,} photos; "
    f"dog/cat guess differs on {((dq >= cq) != (ph.dog >= ph.cat)).sum()}")
os.makedirs(OUT, exist_ok=True)
with open(OUT + r"\pet_head.bin", "wb") as fh:  # layout: int8 W[1000*768] row-major, float32 scale[1000], float32 bias[1000]
    fh.write(Wq.tobytes()); fh.write(scale.astype("<f4").tobytes()); fh.write(b.astype("<f4").tobytes())
meta = {"source": "facebook/dinov2-small-imagenet1k-1-layer (Apache-2.0, Meta), classifier layer only, int8 per-row",
        "input": "the 768 numbers from dinov2_s_image_int8_mixed.onnx (CLS + mean patch token)",
        "layout": {"weight_int8": [1000, 768], "scale_f32": 1000, "bias_f32": 1000, "byte_order": "little"},
        "dog_classes": DOG + WILD_DOG, "cat_classes": CAT, "top_k": TOPK, "blank_std_below": 8, "sure_gap": GAP,
        "rule": "logits = W x + b. rank = how many classes score above the best dog/cat class. If rank >= top_k, or the photo's "
                "64x64 grey thumbnail has std < blank_std_below: ask 'we could not see a cat or dog - use this photo anyway?'. "
                "Dog vs cat: compare best dog logit with best cat logit; pre-fill only if the gap >= sure_gap."}
json.dump(meta, open(OUT + r"\pet_head.json", "w"), indent=1)
log(f"wrote pet_head.bin {os.path.getsize(OUT + r'\pet_head.bin') / 1e6:.2f} MB + pet_head.json (top-{TOPK} rule)")
