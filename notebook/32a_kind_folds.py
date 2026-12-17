"""Step 32a: the fixed picture lists and folds for the wrong-photo branch (steps 32b, 32c).
Same pictures and split as step 29 (seed 0): 4,000 listing photos of one half of the pets (training), 6,000 photos of
the other half + 3,000 Pawpularity photos (only to measure false warnings), and the practice pictures in data/extra
(fake_pet / other_animal / no_animal; ai_pet is never trained on). Folds: StratifiedGroupKFold(5), groups = photos of
the same pet + near-identical pictures (cosine > 0.95 on the shipped DINOv2 numbers), so every photo model is scored on
exactly the same folds. Writes data/kind_branch/{split.npz, folds.npz, files_<class>.npy}."""
import os, glob
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"; C = D + "/cache_256"; OUT = D + "/kind_branch"; os.makedirs(OUT, exist_ok=True)
classes = ["real_pet", "fake_pet", "other_animal", "no_animal"]
names = [os.path.basename(l.strip()) for l in open(C + "/adopt_list.txt", encoding="utf-8") if l.strip()]
pets = np.array([n.rsplit("-", 1)[0] for n in names]); up = np.unique(pets)
rng = np.random.default_rng(0); half = set(rng.permutation(up)[: len(up) // 2]); in_tr = np.array([p in half for p in pets])
i_tr = np.sort(rng.choice(np.where(in_tr)[0], 4000, replace=False)); i_ho = np.sort(rng.choice(np.where(~in_tr)[0], 6000, replace=False))
i_paw = np.sort(rng.choice(9912, 3000, replace=False))
np.savez(OUT + "/split.npz", i_tr=i_tr, i_ho=i_ho, i_paw=i_paw)
for c in classes[1:] + ["ai_pet"]:
    np.save(f"{OUT}/files_{c}.npy", np.array([os.path.basename(f) for f in sorted(glob.glob(f"{D}/extra/{c}/*.jpg"))]))
ED = D + "/extra_emb/dinov2_small_int8"  # written by step 29 (the shipped DINOv2 run)
def cached(c):
    z = np.load(f"{ED}/{c}.npz"); pos = {f: i for i, f in enumerate(z["files"])}; return z["E"][[pos[f] for f in np.load(f"{OUT}/files_{c}.npy")]]
X = np.concatenate([np.load(ED + "/real_train_4000.npy")] + [cached(c) for c in classes[1:]]).astype(np.float64)
y = np.concatenate([np.full(4000, 0)] + [np.full(len(np.load(f"{OUT}/files_{c}.npy")), i) for i, c in enumerate(classes) if i])
Zn = X / np.linalg.norm(X, axis=1, keepdims=True); r_, c_ = [], []
for i in range(0, len(Zn), 2048):
    rr, cc = np.where(Zn[i:i + 2048] @ Zn.T > 0.95); r_.append(rr + i); c_.append(cc)
r_, c_ = np.concatenate(r_), np.concatenate(c_)
pc = np.unique(pets[i_tr], return_inverse=True)[1]
spp = np.array([(np.where(pc == p)[0][0], j) for p in np.unique(pc) for j in np.where(pc == p)[0]])
G = csr_matrix((np.ones(len(r_) + len(spp)), (np.concatenate([r_, spp[:, 0]]), np.concatenate([c_, spp[:, 1]]))), shape=(len(y), len(y)))
_, groups = connected_components(G, directed=False)
fold = np.zeros(len(y), int)
for k, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups)): fold[va] = k
rows = {os.path.basename(l.strip()): i for i, l in enumerate(open(C + "/kind_eval.txt", encoding="utf-8")) if l.strip()}
src = np.concatenate([np.zeros(4000, int)] + [np.ones(len(np.load(f"{OUT}/files_{c}.npy")), int) for c in classes[1:]])
row = np.concatenate([i_tr] + [np.array([rows[f] for f in np.load(f"{OUT}/files_{c}.npy")]) for c in classes[1:]])
np.savez(OUT + "/folds.npz", src=src, row=row, y=y, fold=fold, ai_rows=np.array([rows[f] for f in np.load(f"{OUT}/files_ai_pet.npy")]))
print("pictures per fold", np.bincount(fold), "per class", np.bincount(y))
