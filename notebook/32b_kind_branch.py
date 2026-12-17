"""Step 32b: the wrong-photo branch for the small photo model (step 28 student, TinyViT-5M distilled from DINOv2).
The student stays FROZEN, so its 768 numbers (and every score built on them) do not change. A copy of TinyViT-5M's last
stage, started from the ORIGINAL pretrained weights (ImageNet-22k: it still knows toys, drawings and other animals),
reads the student's stage-3 output and learns real_pet / fake_pet / other_animal / no_animal from labels:
listing photos of the training half of the pets (step 32a) + the practice pictures (data/extra, never shipped).
Cross-entropy (label smoothing 0.1), 1,200 steps of 64 (12 real + 12 more real + 16 / 12 / 12 per other class),
random crop / flip / light colour changes, heat governor (pauses while the GPU is over 80 C).
--fold k trains without fold k (out-of-fold numbers, step 32c); --fold -1 trains on everything (the shipped file).
Fixed settings: chosen on fold 0 only (pretrained start beat the student's own stage; one block was clearly worse).
Usage (gpuenv): for f in 0 1 2 3 4 -1: 32b_kind_branch.py --fold f"""
import os, sys, time, copy, argparse, threading, queue, subprocess
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm
from torchvision.ops import roi_align
p = argparse.ArgumentParser()
p.add_argument("--fold", type=int, required=True); p.add_argument("--init", default="pre", choices=["stu", "pre"])
p.add_argument("--steps", type=int, default=1200); p.add_argument("--bs", type=int, default=64); p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--n_real_extra", type=int, default=8000); p.add_argument("--blocks", type=int, default=2)
p.add_argument("--distill", type=float, default=0.0, help="weight of the extra teacher loss (0 = labels only)")
p.add_argument("--out", default="", help="sub-folder of data/kind_branch for this run")
p.add_argument("--n_general", type=int, default=16, help="unlabelled general pictures per batch (only with --distill)")
a = p.parse_args()
_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"; C = D + "/cache_256"; H = D + "/kind_branch"; OUT = H + ("/" + a.out if a.out else ""); os.makedirs(OUT, exist_ok=True); dev = "cuda"; T0 = time.time()
def log(*x):
    s = f"[{(time.time() - T0) / 60:5.1f} min] fold {a.fold} " + " ".join(str(v) for v in x); print(s, flush=True); open(OUT + "/log.txt", "a").write(s + "\n")
torch.cuda.set_per_process_memory_fraction(0.85); torch.set_num_threads(2); torch.manual_seed(a.fold + 10)
torch.backends.cudnn.benchmark = True
TMAX = 80
def gpu_temp():
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception: return None
class Cache:
    def __init__(self, fn):
        m = np.load(fn, mmap_mode="r"); self.off = m.offset; del m; self.f = open(fn, "rb", buffering=0); self.sz = 256 * 256 * 3
    def read(self, i, out): self.f.seek(self.off + int(i) * self.sz); self.f.readinto(out)
caches = [Cache(C + "/adopt.npy"), Cache(C + "/kind_eval.npy"), Cache(C + "/general.npy")]
Fd = np.load(H + "/folds.npz"); tr = Fd["fold"] != a.fold if a.fold >= 0 else np.ones(len(Fd["y"]), bool)
pools = {k: np.stack([Fd["src"][tr & (Fd["y"] == k)], Fd["row"][tr & (Fd["y"] == k)]], 1) for k in range(4)}
# more real listing photos: pets of the training half that are NOT among the 4,000 (never used for any number)
sp = np.load(H + "/split.npz"); names = [os.path.basename(l.strip()) for l in open(C + "/adopt_list.txt", encoding="utf-8") if l.strip()]
pets = np.array([n.rsplit("-", 1)[0] for n in names]); up = np.unique(pets)
rng0 = np.random.default_rng(0); half = set(rng0.permutation(up)[: len(up) // 2])
used = set(pets[sp["i_tr"]]); ok = np.load(C + "/adopt_ok.npy")
cand = np.where(np.array([p in half and p not in used for p in pets]) & ok)[0]
extra_real = np.sort(np.random.default_rng(1).choice(cand, a.n_real_extra, replace=False))
pools["x"] = np.stack([np.zeros(len(extra_real), int), extra_real], 1)
if a.distill:  # general pictures: no label, only the teacher loss
    gk = np.where(np.load(C + "/general_keep.npy"))[0]; pools["g"] = np.stack([np.full(len(gk), 2), gk], 1)
log("training pools:", {k: len(v) for k, v in pools.items()})
mix = [(0, 12), ("x", 12), (1, 16), (2, 12), (3, 12)] + ([("g", a.n_general)] if a.distill else []); assert sum(c for k, c in mix if k != "g") == a.bs
def batch(rng):
    sel, lab = [], []
    for k, c in mix:
        P = pools[k]; sel.append(P[rng.integers(0, len(P), c)]); lab += [0 if k == "x" else -100 if k == "g" else k] * c
    sel = np.concatenate(sel); out = np.empty((len(sel), 256, 256, 3), np.uint8)
    for j, (s, r) in enumerate(sel): caches[s].read(r, out[j])
    return torch.from_numpy(out).pin_memory(), torch.tensor(lab)
def loader(steps, seed):
    q = queue.Queue(maxsize=6); rng = np.random.default_rng(seed)
    def work():
        for _ in range(steps): q.put(batch(rng))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (b := q.get()) is not None: yield b
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def augment(u8):
    x = u8.permute(0, 3, 1, 2).float() / 255; B = x.shape[0]
    s = torch.randint(150, 257, (B,), device=dev).float(); ox = torch.rand(B, device=dev) * (256 - s); oy = torch.rand(B, device=dev) * (256 - s)
    x = roi_align(x, torch.stack([torch.arange(B, device=dev).float(), ox, oy, ox + s, oy + s], 1), output_size=224, spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(B, device=dev) < 0.5; x[flip] = x[flip].flip(-1)
    br = 1 + 0.3 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5); ct = 1 + 0.3 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    m = x.mean((1, 2, 3), keepdim=True); x = ((x - m) * ct + m) * br
    return (x.clamp(0, 1) - MEAN) / STD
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
st = load_student()
if a.init == "pre":
    pre = timm.create_model("tiny_vit_5m_224.dist_in22k_ft_in1k", pretrained=True, num_classes=0); src_b = pre
else: src_b = st.b
stg = copy.deepcopy(src_b.stages[3]); stg.blocks = stg.blocks[:a.blocks]
br = Branch(stg, copy.deepcopy(src_b.head.norm)).to(dev)
if a.distill:  # the teacher signal: DINOv2's 768 numbers for the same crop (+ its ImageNet pet-check classes)
    import json
    from transformers import AutoModel
    class Teacher(nn.Module):
        def __init__(s): super().__init__(); s.m = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        @torch.no_grad()
        def forward(s, x): o = s.m(pixel_values=x); return torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1)
    teacher = Teacher().to(dev).half().eval(); aux = nn.Linear(320, 768).to(dev)
    ph = json.load(open(_MAIN + "/app/models/pet_head.json")); raw = np.fromfile(_MAIN + "/app/models/pet_head.bin", dtype=np.uint8)
    R_, C_ = ph["layout"]["weight_int8"]; HW = torch.tensor(raw[:R_ * C_].view(np.int8).reshape(R_, C_).astype(np.float32) * raw[R_ * C_:R_ * C_ + 4 * R_].view(np.float32)[:, None], device=dev)
    HB = torch.tensor(raw[R_ * C_ + 4 * R_:R_ * C_ + 8 * R_].view(np.float32).copy(), device=dev)
    Et = torch.tensor(np.load(D + "/extra_emb/dinov2_small_int8/real_train_4000.npy"), device=dev); mu, sd = Et.mean(0), Et.std(0) + 1e-3
trunk = st.b.to(dev).eval()
for q in trunk.parameters(): q.requires_grad_(False)
def trunk2(x):
    y = trunk.patch_embed(x)
    for s in trunk.stages[:3]: y = s(y)
    return y
opt = torch.optim.AdamW([{"params": [q for n, q in br.named_parameters() if not n.startswith("fc")], "lr": a.lr},
                         {"params": list(br.fc.parameters()) + (list(aux.parameters()) if a.distill else []), "lr": a.lr * 5}], weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 5], total_steps=a.steps, pct_start=0.08)
scaler = torch.amp.GradScaler(); pause = 0.0; br.train(); t = time.time()
for step, (u8, lab) in enumerate(loader(a.steps, a.fold + 100), 1):
    x = augment(u8.to(dev, non_blocking=True)); lab = lab.to(dev)
    with torch.autocast("cuda", dtype=torch.float16):
        with torch.no_grad(): y2 = trunk2(x)
        h = br.norm(br.stage(y2.float())).mean((2, 3)); lab_ok = lab >= 0
        loss = F.cross_entropy(br.fc(h)[lab_ok].float(), lab[lab_ok], label_smoothing=0.1)
        if a.distill:
            with torch.no_grad(): tt = teacher(x.half()).float()
            s = aux(h).float()
            l_d = F.mse_loss((s - mu) / sd, (tt - mu) / sd) + 2 * (1 - F.cosine_similarity(s, tt)).mean() + 0.5 * 4 * F.kl_div(
                F.log_softmax((s @ HW.T + HB) / 2, 1), F.log_softmax((tt @ HW.T + HB) / 2, 1), log_target=True, reduction="batchmean")
            loss = loss + a.distill * l_d
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % 50 == 0:
        tc = gpu_temp()
        if tc is not None:
            if tc >= TMAX + 4: pause = min(2.0, pause + 0.25)
            elif tc >= TMAX: pause = min(2.0, pause + 0.08)
            elif tc <= TMAX - 4: pause = max(0.0, pause - 0.03)
        if step % 200 == 0: log(f"step {step}/{a.steps} loss {loss.item():.3f}{f' (teacher part {l_d.item():.3f})' if a.distill else ''} {step * a.bs / (time.time() - t):.0f} img/s GPU {tc} C pause {pause:.2f}s")
    if pause: time.sleep(pause)
torch.save(br.state_dict(), OUT + f"/branch_f{a.fold}.pt"); log("saved")
