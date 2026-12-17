"""Step 28: teach a small licence-safe model to give the same 768 numbers as DINOv2-small (knowledge distillation).
Teacher: facebook/dinov2-small (Apache-2.0), embedding = [CLS 384 | mean patch 384], exactly as the shipped ONNX file.
Student: a small timm backbone (MIT / Apache-2.0 weights) + one linear layer to 768.
Training photos: the step-25 cache (adoption train+test photos, no labels used) plus optional extra caches
(COCO / practice pictures) so non-pet pictures are copied well too. Pawpularity photos are NEVER used for training:
they are the clean test (cosine to the teacher, and Pawpularity RMSE from a ridge on the student's numbers).
Loss: MSE on per-dimension standardised embeddings + (1 - cosine) + KL on the 1000 ImageNet classes of the
pet-check head (so the cat/dog check keeps working).
Usage: gpuenv python 28_distill_small.py --student tiny_vit_5m_224.dist_in22k_ft_in1k --epochs 12 --tag tinyvit5m"""
import os, sys, time, json, argparse, threading, queue
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--student", default="tiny_vit_5m_224.dist_in22k_ft_in1k")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--bs", type=int, default=96)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--tag", default="student")
p.add_argument("--extra", default="")  # comma list of extra cache names in data/cache_256
p.add_argument("--max_minutes", type=float, default=600)
p.add_argument("--resume", action="store_true")
p.add_argument("--init", default="", help="start from this student state dict (fine-tune)")
p.add_argument("--extra_frac", type=float, default=0.0, help="share of each batch taken from the --extra caches")
p.add_argument("--steps_per_epoch", type=int, default=0)
p.add_argument("--stylize", type=float, default=0.0, help="share of photos turned into a sketch / cartoon / pencil picture")
p.add_argument("--ood_eval", default="", help="cache name of never-trained-on test pictures: cosine to the teacher per epoch")
a = p.parse_args()

_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"; C = D + "/cache_256"; OUT = D + f"/distill/{a.tag}"; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*x):
    s = f"[{(time.time() - T0) / 60:6.1f} min] " + " ".join(str(v) for v in x)
    print(s, flush=True); open(OUT + "/log.txt", "a").write(s + "\n")
dev = "cuda"
# Windows drivers quietly spill to normal RAM when the 6 GB card is full (slow, and it ate 8 GB of RAM once).
# Cap PyTorch below the card size so it stops with a clear out-of-memory error instead.
torch.cuda.set_per_process_memory_fraction(0.85)
torch.set_num_threads(2)  # the GPU does the work; fewer CPU threads = less heat
import subprocess
TMAX = float(os.environ.get("TMAX", 80))  # laptop: pause between steps while the GPU is hotter than this
def gpu_temp():
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception: return None
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True

# ---------- data ----------
class Cache:  # plain file reads, NOT a memory map: Windows counts mapped pages as used RAM (the watchdog killed a run)
    def __init__(self, fn):
        m = np.load(fn, mmap_mode="r"); self.n, self.off = len(m), m.offset; del m
        self.fn, self.sz = fn, 256 * 256 * 3; self.f = open(fn, "rb", buffering=0)
    def __len__(self): return self.n
    def read(self, i, out): self.f.seek(self.off + int(i) * self.sz); self.f.readinto(out)
    def rows(self, i0, i1):
        out = np.empty((i1 - i0, 256, 256, 3), np.uint8); self.f.seek(self.off + i0 * self.sz); self.f.readinto(out); return out
srcs = [Cache(C + "/adopt.npy")] + [Cache(f"{C}/{n}.npy") for n in a.extra.split(",") if n]
# an extra cache may come with <name>_keep.npy (bool): pictures to use (near-copies of test pictures removed, step 28b)
keeps = [np.arange(len(srcs[0]))] + [np.where(np.load(f"{C}/{n}_keep.npy"))[0] if os.path.exists(f"{C}/{n}_keep.npy") else np.arange(len(s))
                                     for n, s in zip([n for n in a.extra.split(",") if n], srcs[1:])]
sizes = [len(k) for k in keeps]; N = sum(sizes); offs = np.cumsum([0] + [len(s) for s in srcs])
log("training photos:", sizes, "total", N, f"(extra share per batch {a.extra_frac:.0%})" if a.extra_frac else "")
paw = Cache(C + "/paw.npy")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def fetch(idx):
    idx = np.sort(idx); out = np.empty((len(idx), 256, 256, 3), np.uint8)
    for j, i in enumerate(idx):
        k = np.searchsorted(offs, i, side="right") - 1; srcs[k].read(i - offs[k], out[j])
    return out

def pick(rng, bs):
    if not a.extra_frac or len(srcs) == 1: return np.concatenate([offs[k] + keeps[k][rng.integers(0, len(keeps[k]), c)] for k, c in
                                                                  enumerate(rng.multinomial(bs, np.array(sizes) / N)) if c])
    ne = int(round(bs * a.extra_frac)); ex = np.array(sizes[1:], float)
    parts = [keeps[0][rng.integers(0, sizes[0], bs - ne)]]
    for k, c in enumerate(rng.multinomial(ne, ex / ex.sum()), 1):
        if c: parts.append(offs[k] + keeps[k][rng.integers(0, sizes[k], c)])
    return np.concatenate(parts)
def loader(steps, bs, seed):
    q = queue.Queue(maxsize=6); rng = np.random.default_rng(seed)
    def work():
        for _ in range(steps): q.put(torch.from_numpy(fetch(pick(rng, bs))).pin_memory())
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while True:
        b = q.get()
        if b is None: return
        yield b

from torchvision.ops import roi_align
def augment(u8):  # u8: B x 256 x 256 x 3 uint8 on GPU -> normalised B x 3 x 224 x 224, random crop/scale/flip/colour
    x = u8.permute(0, 3, 1, 2).float() / 255; B = x.shape[0]
    s = torch.randint(150, 257, (B,), device=dev).float()
    ox = torch.rand(B, device=dev) * (256 - s); oy = torch.rand(B, device=dev) * (256 - s)
    boxes = torch.stack([torch.arange(B, device=dev).float(), ox, oy, ox + s, oy + s], 1)
    x = roi_align(x, boxes, output_size=224, spatial_scale=1.0, sampling_ratio=2, aligned=True)  # one batched crop + resize
    flip = torch.rand(B, device=dev) < 0.5; x[flip] = x[flip].flip(-1)
    br = 1 + 0.25 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5); ct = 1 + 0.25 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    m = x.mean((1, 2, 3), keepdim=True); x = ((x - m) * ct + m) * br
    if a.stylize:
        pick_ = torch.rand(B, device=dev) < a.stylize
        if pick_.any(): x[pick_] = stylize(x[pick_].clamp(0, 1))
    return (x.clamp(0, 1) - MEAN) / STD

SOBEL = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=dev).view(1, 1, 3, 3)
def stylize(x):  # drawing-like versions of real photos (no test picture is used): the teacher labels them for free
    B = x.shape[0]; g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    e = torch.sqrt(F.conv2d(g, SOBEL, padding=1) ** 2 + F.conv2d(g, SOBEL.transpose(2, 3), padding=1) ** 2)
    e = (e / (torch.quantile(e.flatten(1), 0.98, dim=1).view(B, 1, 1, 1) + 1e-6)).clamp(0, 1)
    k = torch.randint(0, 4, (B,), device=dev).view(B, 1, 1, 1)
    sketch = (1 - (1.5 * e).clamp(0, 1)).expand(-1, 3, -1, -1)                       # black lines on white
    L = torch.randint(3, 6, (B, 1, 1, 1), device=dev).float()
    cartoon = (torch.round(x * L) / L) * (1 - (1.5 * e).clamp(0, 1))                     # flat colours + outlines
    pencil = ((0.6 * g + 0.4) * (1 - e)).expand(-1, 3, -1, -1)                            # soft grey pencil
    paint = F.avg_pool2d(torch.round(x * 6) / 6, 5, 1, 2)                                 # blotchy painting
    return torch.where(k == 0, sketch, torch.where(k == 1, cartoon, torch.where(k == 2, pencil, paint)))

def center(u8):
    x = u8[:, 16:240, 16:240].permute(0, 3, 1, 2).float() / 255
    return (x - MEAN) / STD

# ---------- models ----------
from transformers import AutoModel
import timm
class Teacher(nn.Module):
    def __init__(self):
        super().__init__(); self.m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    @torch.no_grad()
    def forward(self, x):
        o = self.m(pixel_values=x); return torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1)
teacher = Teacher().to(dev).half().eval()

class Student(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.b = timm.create_model(name, pretrained=True, num_classes=0)
        self.proj = nn.Linear(self.b.num_features, 768)
    def forward(self, x): return self.proj(self.b(x))
student = Student(a.student).to(dev)
if a.init: student.load_state_dict(torch.load(a.init, map_location=dev)); log("started from", a.init)
nparam = sum(p.numel() for p in student.parameters()) / 1e6
log(f"student {a.student}: {nparam:.2f}M params (int8 file about {nparam * 1.02:.1f} MB)")

# pet-check head (ImageNet 1000 classes on the 768 numbers), from the shipped int8 file
ph = json.load(open(_MAIN + "/app/models/pet_head.json")); raw = np.fromfile(_MAIN + "/app/models/pet_head.bin", dtype=np.uint8)
R, Cc = ph["layout"]["weight_int8"]; W8 = raw[:R * Cc].view(np.int8).reshape(R, Cc).astype(np.float32)
sc = raw[R * Cc:R * Cc + 4 * R].view(np.float32); bi = raw[R * Cc + 4 * R:R * Cc + 8 * R].view(np.float32)
HW = torch.tensor(W8 * sc[:, None], device=dev); HB = torch.tensor(bi, device=dev)

# per-dimension mean/std of teacher embeddings (from 3,000 training photos)
with torch.no_grad():
    E = torch.cat([teacher(center(torch.from_numpy(fetch(np.arange(i, i + 100))).to(dev)).half()).float() for i in range(0, 3000, 100)])
mu, sd = E.mean(0), E.std(0) + 1e-3

# Pawpularity hold-out: teacher embeddings already saved (same preprocessing)
paw_teacher = np.load(D + "/paw_dinov2_s.npy").astype(np.float32)
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import kendalltau
y = pd.read_csv(D + "/raw/petfinder-pawpularity-score/train.csv")["Pawpularity"].values.astype(float)
Bc = np.load(D + "/clip_b32_train.npy").astype(np.float32); S = Bc @ Bc.T; np.fill_diagonal(S, 0)
r, c = np.where(np.triu(S > 0.95)); _, groups = connected_components(csr_matrix((np.ones(len(r)), (r, c)), shape=(len(y), len(y))), directed=False)
del S, Bc
folds = list(GroupKFold(5).split(paw_teacher, y, groups))
def paw_rmse(Emb):
    best = None
    for alpha in (300, 1000, 3000, 10000):
        oof = np.zeros(len(y))
        for tr, va in folds: oof[va] = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Emb[tr], y[tr]).predict(Emb[va])
        rm = np.sqrt(np.mean((y - oof) ** 2))
        if best is None or rm < best[0]: best = (rm, alpha, (1 + kendalltau(oof, y).statistic) / 2)
    return best

@torch.no_grad()
def embed_paw(model):
    model.eval(); out = []
    for i in range(0, len(paw), 128):
        x = center(torch.from_numpy(paw.rows(i, min(i + 128, len(paw)))).to(dev))
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x).float().cpu())
    model.train(); return torch.cat(out).numpy()

ood = Cache(f"{C}/{a.ood_eval}.npy") if a.ood_eval else None
@torch.no_grad()
def embed_cache(model, cache, half=False):
    model.eval(); out = []
    for i in range(0, len(cache), 128):
        x = center(torch.from_numpy(cache.rows(i, min(i + 128, len(cache)))).to(dev))
        if half: out.append(model(x.half()).float().cpu())
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16): out.append(model(x).float().cpu())
    model.train(); return torch.cat(out).numpy()
ood_t = embed_cache(teacher, ood, half=True) if ood else None
def evaluate(tagline):
    Es = embed_paw(student)
    if ood is not None:
        Eo = embed_cache(student, ood); co = (Eo * ood_t).sum(1) / np.linalg.norm(Eo, axis=1) / np.linalg.norm(ood_t, axis=1)
        log(f"{tagline}: test pictures that are not pet photos ({len(co)}): cos to teacher mean {co.mean():.4f}, 10th percentile {np.percentile(co, 10):.3f}")
    cos = (Es * paw_teacher).sum(1) / np.linalg.norm(Es, axis=1) / np.linalg.norm(paw_teacher, axis=1)
    rm, al, pairs = paw_rmse(Es)
    t1 = (paw_teacher @ (W8 * sc[:, None]).T + bi).argmax(1); s1 = (Es @ (W8 * sc[:, None]).T + bi).argmax(1)
    log(f"{tagline}: Pawpularity RMSE {rm:.3f} (alpha {al}) pairs {pairs:.1%} | cos to teacher mean {cos.mean():.4f} min {cos.min():.3f} "
        f"| ImageNet top-1 agrees with teacher {np.mean(t1 == s1):.1%}")
    return rm, Es

# ---------- train ----------
steps_per_epoch = a.steps_per_epoch or N // a.bs; total = steps_per_epoch * a.epochs
opt = torch.optim.AdamW([{"params": student.b.parameters(), "lr": a.lr}, {"params": student.proj.parameters(), "lr": a.lr * 3}], weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 3], total_steps=total, pct_start=0.1 if a.init else 0.04, anneal_strategy="cos")
log(f"{a.epochs} epochs x {steps_per_epoch} steps, batch {a.bs}")
best = (99, -1); step = 0; tl = time.time(); pause = 0.0; temp = None; start_ep = 0
if a.resume and os.path.exists(OUT + "/last.pt"):  # carry on after a stop (watchdog: low RAM / too hot)
    ck = torch.load(OUT + "/last.pt", map_location=dev, weights_only=False)
    student.load_state_dict(ck["student"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    start_ep, step, best = ck["ep"], ck["step"], tuple(ck["best"]); pause = ck.get("pause", 0.6)
    log(f"resumed after epoch {start_ep} (best so far {best[0]:.3f} at epoch {best[1]})")
if a.init and not a.resume: evaluate("before fine-tune")
for ep in range(start_ep, a.epochs):
    run = 0.0
    for u8 in loader(steps_per_epoch, a.bs, seed=ep):
        u8 = u8.to(dev, non_blocking=True)
        x = augment(u8)
        with torch.no_grad(): t = teacher(x.half()).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = student(x).float()
        l_mse = F.mse_loss((s - mu) / sd, (t - mu) / sd)
        l_cos = (1 - F.cosine_similarity(s, t)).mean()
        tl_ = t @ HW.T + HB; sl_ = s @ HW.T + HB
        l_kl = F.kl_div(F.log_softmax(sl_ / 2, 1), F.log_softmax(tl_ / 2, 1), log_target=True, reduction="batchmean") * 4
        loss = l_mse + 2 * l_cos + 0.5 * l_kl
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0); opt.step(); sched.step()
        run += loss.item(); step += 1
        if step % 25 == 0:  # thermal governor: more pause when hot, less when cool
            temp = gpu_temp()
            if temp is not None:
                if temp >= TMAX + 4: pause = min(pause + 0.25, 2.0)
                elif temp >= TMAX: pause = min(pause + 0.08, 2.0)
                elif temp <= TMAX - 4: pause = max(pause - 0.03, 0.0)
        if pause: time.sleep(pause)
        if step in (10, 50):
            import psutil
            log(f"step {step}: GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, process RAM {psutil.Process().memory_info().rss / 2**30:.2f} GB, "
                f"{step * a.bs / (time.time() - tl):.0f} img/s so far")
        if step % 200 == 0:
            log(f"ep {ep + 1} step {step}/{total} loss {run / 200:.4f} (mse {l_mse.item():.3f} cos {l_cos.item():.4f} kl {l_kl.item():.3f}) "
                f"{200 * a.bs / (time.time() - tl):.0f} img/s | GPU {temp} C, pause {pause:.2f}s/step"); run = 0.0; tl = time.time()
        if (time.time() - T0) / 60 > a.max_minutes: break
    rm, Es = evaluate(f"after epoch {ep + 1}")
    if a.init: torch.save(student.state_dict(), OUT + f"/ep{ep + 1}.pt")  # fine-tune: keep every epoch to choose from
    if rm < best[0]:
        best = (rm, ep + 1); torch.save(student.state_dict(), OUT + "/best.pt"); np.save(OUT + "/paw_student.npy", Es)
    torch.save({"student": student.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "ep": ep + 1, "step": step,
                "best": list(best), "pause": pause}, OUT + "/last.tmp.pt")
    os.replace(OUT + "/last.tmp.pt", OUT + "/last.pt")
    if (time.time() - T0) / 60 > a.max_minutes: log("time budget reached"); break
log(f"best Pawpularity RMSE {best[0]:.3f} at epoch {best[1]} (teacher DINOv2-small: 17.754, shipped int8: 17.761)")
json.dump({"student": a.student, "params_m": nparam, "best_rmse": best[0], "best_epoch": best[1]}, open(OUT + "/summary.json", "w"))
