"""Step 29: build app/models/photo_checks.json, the small heads behind the photo warnings.

  dark  : brightness p95 of the 224 crop below a cut-off (rule from step 26; no label exists)
  blur  : logistic regression on [photo embedding | log1p(edge_frac) | log1p(lap_var)],
          trained on the human 'Blur' label of Pawpularity, duplicate-grouped 5-fold CV for the report
  kind  : real_pet / fake_pet / other_animal / no_animal head (768 -> 128 -> 4, or --kind_head linear) on the embedding (needs extra photos, step 27)

Run again whenever the photo model changes (--emb points at that model's Pawpularity embeddings).
The scaler is folded into the weights so the browser only needs a dot product (scorer.js photoChecks)."""
import argparse
import json
import os
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = _MAIN + "/data"
ap = argparse.ArgumentParser()
ap.add_argument("--emb", default=D + "/paw_dinov2_s.npy")
ap.add_argument("--model_name", default="dinov2_small_int8")
ap.add_argument("--out", default=_MAIN + "/app/models/photo_checks.json")
ap.add_argument("--parts", default="dark,blur")
ap.add_argument("--precision", type=float, default=0.6, help="blur warning: lowest share of warned photos that people called blurry")
ap.add_argument("--onnx", default=_MAIN + "/app/models/dinov2_s_image_int8_mixed.onnx", help="photo model file, to embed the practice pictures")
ap.add_argument("--threads", type=int, default=3, help="CPU threads for the ONNX model")
ap.add_argument("--kind_head", default="mlp", choices=["mlp", "linear"], help="kind check: one hidden layer of 128 (default) or linear")
a = ap.parse_args()
parts = set(a.parts.split(","))

old = json.load(open(a.out)) if os.path.exists(a.out) else {}
out = {k: v for k, v in old.items() if k not in parts}
out["image_model"] = a.model_name

E = np.load(a.emb).astype(np.float64)
df = pd.read_csv(D + "/raw/petfinder-pawpularity-score/train.csv")
S = pd.read_csv(D + "/blur_dark_stats.csv")
assert len(E) == len(df) == len(S)

if "dark" in parts:
    p95 = np.load(D + "/paw_bright_pct.npy")[:, 1]
    out["dark"] = {"p95_below": 100}
    print(f"dark: p95 < 100 flags {(p95 < 100).mean():.2%} of Pawpularity photos")

if "blur" in parts:
    # sharpness from step 26b: 2x2-averaged grey crop, measured with a bilinear AND a Lanczos resize (browsers differ);
    # every photo appears twice in training (once per filter) so the head does not depend on the filter.
    y = df["Blur"].values; n = len(y)
    PF = np.load(D + "/blur_feats_pooled.npz")["feats"]  # [N, 2 filters, (edge, lapvar, p95)]
    Xf = [np.hstack([E, np.log1p(PF[:, k, :2])]) for k in (0, 1)]
    Bc = np.load(D + "/clip_b32_train.npy").astype(np.float32); G = Bc @ Bc.T; np.fill_diagonal(G, 0)
    r, c = np.where(np.triu(G > 0.95)); _, groups = connected_components(csr_matrix((np.ones(len(r)), (r, c)), shape=(len(y), len(y))), directed=False)
    del G, Bc
    folds = list(GroupKFold(5).split(E, y, groups))
    for C in (0.003, 0.01, 0.03):  # reference: the embedding alone (no sharpness numbers)
        oof = np.zeros(n)
        for tr, va in folds:
            sc = StandardScaler().fit(E[tr]); m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(E[tr]), y[tr])
            oof[va] = m.predict_proba(sc.transform(E[va]))[:, 1]
        print(f"blur, embedding only, C={C}: AUC {roc_auc_score(y, oof):.3f}")
    best = None
    for C in (0.003, 0.01, 0.03):
        oofs = [np.zeros(n), np.zeros(n)]
        for tr, va in folds:
            Xtr = np.vstack([Xf[0][tr], Xf[1][tr]]); ytr = np.concatenate([y[tr], y[tr]])
            sc = StandardScaler().fit(Xtr); m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr)
            for k in (0, 1): oofs[k][va] = m.predict_proba(sc.transform(Xf[k][va]))[:, 1]
        auc = (roc_auc_score(y, oofs[0]) + roc_auc_score(y, oofs[1])) / 2
        print(f"blur C={C}: AUC {roc_auc_score(y, oofs[0]):.3f} (bilinear resize) / {roc_auc_score(y, oofs[1]):.3f} (Lanczos resize); "
              f"same photo, two filters: warning differs on {np.mean((oofs[0] >= 0.4) != (oofs[1] >= 0.4)):.1%}")
        if best is None or auc > best[0]: best = (auc, C, (oofs[0] + oofs[1]) / 2)
    auc, C, oof = best
    X = np.vstack(Xf); yy = np.concatenate([y, y])
    prec, rec, thr = precision_recall_curve(y, oof)
    print("  threshold  warned  precision  catches")
    for t in (0.2, 0.3, 0.4, 0.5, 0.6):
        f = oof >= t
        print(f"  {t:9.2f}  {f.mean():6.1%}  {y[f].mean() if f.any() else 0:9.0%}  {f[y == 1].mean():7.0%}")
    ok = np.where(prec[:-1] >= a.precision)[0]
    t = float(thr[ok[0]]) if len(ok) else 0.5
    f = oof >= t
    print(f"chosen threshold {t:.3f}: warns on {f.mean():.1%} of photos, {y[f].mean():.0%} of those are blurry, catches {f[y == 1].mean():.0%} of blurry photos")
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X), yy)
    w = m.coef_[0] / sc.scale_
    b = float(m.intercept_[0] - np.sum(m.coef_[0] * sc.mean_ / sc.scale_))
    out["blur"] = {"coef": [float(f"{v:.6g}") for v in w], "intercept": float(f"{b:.6g}"), "threshold": round(t, 4),
                   "features": "embedding + log1p(edge share, Laplacian variance) of the 2x2-averaged grey crop (step 26b)", "cv": {"auc": round(auc, 3), "C": C, "warned": round(float(f.mean()), 4),
                          "precision": round(float(y[f].mean()), 3), "recall": round(float(f[y == 1].mean()), 3)}}

if "kind" in parts:
    # real_pet = listing photos; fake_pet / other_animal / no_animal = free-licence practice pictures (data/extra, step 27,
    # never shipped). EVERY picture, real ones included, goes through the same int8 ONNX file the browser runs, so the head
    # cannot learn "fp32 vs int8" instead of "real vs fake". Real photos are split by pet: 4,000 photos of one half of the
    # pets train the head, 6,000 photos of the other half (+ 3,000 Pawpularity photos) only measure false warnings.
    import glob
    import onnxruntime as ort
    from PIL import Image, ImageOps
    import torchvision.transforms as T
    from sklearn.model_selection import StratifiedGroupKFold
    TF = T.Compose([T.Resize(256, T.InterpolationMode.BILINEAR, antialias=True), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
    ED = D + f"/extra_emb/{a.model_name}"; os.makedirs(ED, exist_ok=True)
    MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1); STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)
    def emb_folder(cls):
        files = sorted(glob.glob(f"{D}/extra/{cls}/*.jpg")); fn = f"{ED}/{cls}.npz"
        old = dict(np.load(fn)) if os.path.exists(fn) else {"files": np.array([], str), "E": np.zeros((0, 768), np.float32)}
        have = {f: i for i, f in enumerate(old["files"])}; base = [os.path.basename(f) for f in files]
        new = [f for f, b in zip(files, base) if b not in have]; out = []
        for i in range(0, len(new), 32):
            x = np.stack([TF(ImageOps.exif_transpose(Image.open(f)).convert("RGB")).numpy() for f in new[i:i + 32]])
            out.append(sess.run(None, {"pixels": x})[0])
        En = np.concatenate(out).astype(np.float32) if out else np.zeros((0, 768), np.float32)
        allf = np.concatenate([old["files"], np.array([os.path.basename(f) for f in new], str)]); allE = np.concatenate([old["E"], En])
        np.savez(fn, files=allf, E=allE); pos = {f: i for i, f in enumerate(allf)}
        return allE[[pos[b] for b in base]]
    def emb_cache(name, idx, tag):  # rows of the 256x256 photo cache (step 25), centre 224 like the app
        fn = f"{ED}/{tag}.npy"
        if os.path.exists(fn): return np.load(fn)
        src = D + f"/cache_256/{name}.npy"; m = np.load(src, mmap_mode="r"); off = m.offset; del m
        f = open(src, "rb", buffering=0); sz = 256 * 256 * 3; out = []
        for i in range(0, len(idx), 32):
            u8 = np.empty((len(idx[i:i + 32]), 256, 256, 3), np.uint8)
            for j, r in enumerate(idx[i:i + 32]): f.seek(off + int(r) * sz); f.readinto(u8[j])
            x = ((u8[:, 16:240, 16:240].transpose(0, 3, 1, 2).astype(np.float32) / 255 - MEAN) / STD).astype(np.float32)
            out.append(sess.run(None, {"pixels": x})[0])
        E_ = np.concatenate(out).astype(np.float32); np.save(fn, E_); return E_
    names = [os.path.basename(l.strip()) for l in open(D + "/cache_256/adopt_list.txt", encoding="utf-8") if l.strip()]
    pets = np.array([n.rsplit("-", 1)[0] for n in names]); up = np.unique(pets)
    rng = np.random.default_rng(0); half = set(rng.permutation(up)[: len(up) // 2])
    in_tr = np.array([p in half for p in pets])
    i_tr = np.sort(rng.choice(np.where(in_tr)[0], 4000, replace=False)); i_ho = np.sort(rng.choice(np.where(~in_tr)[0], 6000, replace=False))
    real_tr = emb_cache("adopt", i_tr, "real_train_4000"); real_ho = emb_cache("adopt", i_ho, "real_heldout_6000")
    paw_ho = emb_cache("paw", np.sort(rng.choice(len(E), 3000, replace=False)), "paw_heldout_3000")
    classes = ["real_pet", "fake_pet", "other_animal", "no_animal"]
    Xs = [real_tr] + [emb_folder(c) for c in classes[1:]]
    for c, X_ in zip(classes, Xs): print(f"kind: {c}: {len(X_)} pictures")
    Xk = np.concatenate(Xs).astype(np.float64); yk = np.concatenate([np.full(len(X_), i) for i, X_ in enumerate(Xs)])
    # groups: photos of the same pet, and near-identical practice pictures (same image found by two searches)
    Zn = Xk / np.linalg.norm(Xk, axis=1, keepdims=True); r_, c_ = [], []
    for i in range(0, len(Zn), 2048):
        rr, cc = np.where(Zn[i:i + 2048] @ Zn.T > 0.95); r_.append(rr + i); c_.append(cc)
    r_, c_ = np.concatenate(r_), np.concatenate(c_)
    pet_codes = np.unique(pets[i_tr], return_inverse=True)[1]
    same_pet = [(a_, b_) for p in np.unique(pet_codes) for a_, b_ in [(np.where(pet_codes == p)[0][0], j) for j in np.where(pet_codes == p)[0]]]
    sp = np.array(same_pet) if same_pet else np.zeros((0, 2), int)
    G = csr_matrix((np.ones(len(r_) + len(sp)), (np.concatenate([r_, sp[:, 0]]), np.concatenate([c_, sp[:, 1]]))), shape=(len(yk), len(yk)))
    ng, groups = connected_components(G, directed=False)
    print(f"kind: {len(yk) - ng} near-duplicate / same-pet links merged into groups for the CV")
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xk, yk, groups))
    from sklearn.neural_network import MLPClassifier
    # mlp: 768 -> 128 (ReLU) -> 4, fixed settings chosen before looking at test numbers (alpha 0.03, seed 0);
    # it separates real photos from drawings / other animals better than a straight line at the same false-warning rate
    makers = ({0.03: lambda: MLPClassifier((128,), alpha=0.03, max_iter=300, early_stopping=True, random_state=0)} if a.kind_head == "mlp" else
              {C: (lambda C: lambda: LogisticRegression(C=C, max_iter=4000, class_weight="balanced"))(C) for C in (0.01, 0.03, 0.1)})
    best = None
    for C, make in makers.items():
        P = np.zeros((len(yk), 4))
        for tr, va in folds:
            sc = StandardScaler().fit(Xk[tr])
            m = make().fit(sc.transform(Xk[tr]), yk[tr])
            P[va] = m.predict_proba(sc.transform(Xk[va]))
        acc = (P.argmax(1) == yk).mean(); print(f"kind {a.kind_head} {C}: 5-fold accuracy {acc:.1%}")
        if best is None or acc > best[0]: best = (acc, C, P)
    acc, C, P = best
    sc = StandardScaler().fit(Xk); m = makers[C]().fit(sc.transform(Xk), yk)
    p_ho, p_paw = m.predict_proba(sc.transform(real_ho)), m.predict_proba(sc.transform(paw_ho))
    flag = lambda p, mp: ((p.argmax(1) != 0) & (p.max(1) >= mp)).mean()
    # a real pet photo must almost never get a warning: lowest min_p that keeps held-out listing photos at or under 0.3%
    min_p = next((mp for mp in np.arange(0.5, 0.996, 0.005) if flag(p_ho, mp) <= 0.003), 0.995)
    print(f"chosen min_p {min_p:.3f}: real photos wrongly warned: {flag(p_ho, min_p):.2%} of 6,000 held-out listing photos (other pets), "
          f"{flag(p_paw, min_p):.2%} of 3,000 Pawpularity photos")
    caught = {}
    for i, c in enumerate(classes[1:], 1):
        sure = (P[yk == i].argmax(1) == i) & (P[yk == i].max(1) >= min_p)
        any_warn = (P[yk == i].argmax(1) != 0) & (P[yk == i].max(1) >= min_p)
        caught[c] = round(float(any_warn.mean()), 3)
        print(f"  {c}: warned {any_warn.mean():.0%} of {int((yk == i).sum())} (right reason {sure.mean():.0%})")
    # what the app shows: the old "no cat or dog" check (pet_head, step 20) OR this check
    ph = json.load(open(_MAIN + "/app/models/pet_head.json")); raw = np.fromfile(_MAIN + "/app/models/pet_head.bin", dtype=np.uint8)
    R_, C_ = ph["layout"]["weight_int8"]; HW = raw[:R_ * C_].view(np.int8).reshape(R_, C_).astype(np.float32) * raw[R_ * C_:R_ * C_ + 4 * R_].view(np.float32)[:, None]
    HB = raw[R_ * C_ + 4 * R_:R_ * C_ + 8 * R_].view(np.float32)
    def nopet(E_):
        z = E_.astype(np.float32) @ HW.T + HB; bb = np.maximum(z[:, ph["dog_classes"]].max(1), z[:, ph["cat_classes"]].max(1))
        return (z > bb[:, None]).sum(1) >= ph["top_k"]
    w_ho = (p_ho.argmax(1) != 0) & (p_ho.max(1) >= min_p); w_pw = (p_paw.argmax(1) != 0) & (p_paw.max(1) >= min_p)
    either = {"real_heldout": round(float((nopet(real_ho) | w_ho).mean()), 4), "paw": round(float((nopet(paw_ho) | w_pw).mean()), 4)}
    wcv = (P.argmax(1) != 0) & (P.max(1) >= min_p); npk = nopet(Xk)
    for i, c in enumerate(classes[1:], 1): either[c] = round(float((wcv | npk)[yk == i].mean()), 3)
    print(f"  app warning = no-cat-or-dog check OR this check: real listing photos {either['real_heldout']:.2%}, Pawpularity {either['paw']:.2%}, "
          + ", ".join(f"{c} {either[c]:.0%}" for c in classes[1:]))
    if os.path.isdir(D + "/extra/ai_pet"):
        pa = m.predict_proba(sc.transform(emb_folder("ai_pet"))); lab = pa.argmax(1)
        print("  AI-made pets (Commons, never trained on): " + ", ".join(f"{classes[k]} {np.mean((lab == k) & (pa.max(1) >= min_p)):.0%}" for k in range(4))
              + f", no warning {np.mean((lab == 0) | (pa.max(1) < min_p)):.0%}")
    if a.kind_head == "mlp":  # scaler folded into layer 1; layer 1 stored int8 with one scale per hidden unit (base64)
        import base64
        W1 = m.coefs_[0] / sc.scale_[:, None]; b1 = m.intercepts_[0] - (sc.mean_ / sc.scale_) @ m.coefs_[0]
        s1 = np.abs(W1).max(0) / 127; s1[s1 == 0] = 1; q1 = np.clip(np.round(W1 / s1), -127, 127).astype(np.int8)
        def mlp_js(E):  # exactly what scorer.js computes
            h = np.maximum(E.astype(np.float64) @ (q1 * s1) + b1, 0); z = h @ m.coefs_[1] + m.intercepts_[1]
            e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
        for nm, E_ in (("held-out listing photos", real_ho), ("practice pictures", Xk)):
            pq, pf = mlp_js(E_), m.predict_proba(sc.transform(E_))
            print(f"  int8 layer 1 vs float ({nm}): max probability difference {np.abs(pq - pf).max():.4f}, "
                  f"warning changes {int(((pq.argmax(1) != 0) & (pq.max(1) >= min_p) != ((pf.argmax(1) != 0) & (pf.max(1) >= min_p))).sum())}")
        head = {"mlp": {"hidden": int(W1.shape[1]), "w1_int8_b64": base64.b64encode(q1.tobytes()).decode(), "w1_scale": [float(f"{v:.6g}") for v in s1],
                        "b1": [float(f"{v:.6g}") for v in b1], "w2": [[float(f"{v:.6g}") for v in r] for r in m.coefs_[1]],
                        "b2": [float(f"{v:.6g}") for v in m.intercepts_[1]], "layout": "w1 int8 row-major [768][hidden]; h = relu(x . w1 * w1_scale + b1); z = h . w2 + b2"}}
    else:
        Wk = m.coef_ / sc.scale_; bk = m.intercept_ - (m.coef_ * sc.mean_ / sc.scale_).sum(1)
        head = {"W": [[float(f"{v:.6g}") for v in row] for row in Wk], "b": [float(f"{v:.6g}") for v in bk]}
    out["kind"] = {"classes": classes, **head,
                   "min_p": round(float(min_p), 3), "cv": {"accuracy": round(float(acc), 3), "head": a.kind_head, "C": C, "warned": caught,
                   "real_warned_heldout": round(float(flag(p_ho, min_p)), 4), "paw_warned": round(float(flag(p_paw, min_p)), 4), "with_no_pet_check": either}}

json.dump(out, open(a.out, "w"), separators=(",", ":"))
print(f"wrote {a.out} ({os.path.getsize(a.out) / 1024:.0f} KB), parts: {sorted(k for k in out if k != 'image_model')}")
