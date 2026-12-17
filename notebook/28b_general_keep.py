"""Step 28b: before fine-tuning on the unlabelled general pictures (step 27 general_*), drop every picture that is a
near-copy (DINOv2 cosine > 0.92) of a TEST picture of the photo checks (data/extra fake_pet / other_animal / no_animal /
ai_pet), so the photo-check numbers stay honest. Writes data/cache_256/general_keep.npy (bool per general picture).
Needs the caches made by step 25: general.npy (general_* pictures) and kind_eval.npy (the test pictures)."""
import os, numpy as np, torch
from transformers import AutoModel
_MAIN = os.environ.get("MARGINAL_PAW_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = _MAIN + "/data/cache_256"; dev = "cuda"
m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).half().eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
@torch.no_grad()
def emb(name):
    A = np.load(f"{C}/{name}.npy"); out = []  # small caches: fine to read whole
    for i in range(0, len(A), 128):
        x = torch.from_numpy(A[i:i + 128, 16:240, 16:240]).to(dev).permute(0, 3, 1, 2).float() / 255
        o = m(pixel_values=((x - MEAN) / STD).half()); out.append(torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1).float())
    E = torch.cat(out); return E / E.norm(dim=1, keepdim=True)
G, T = emb("general"), emb("kind_eval")
mx = torch.cat([(G[i:i + 1024] @ T.T).max(1).values for i in range(0, len(G), 1024)]).cpu().numpy()
ok = np.load(f"{C}/general_ok.npy"); keep = (mx <= 0.92) & ok
np.save(f"{C}/general_keep.npy", keep)
print(f"general pictures: {len(keep)}, unreadable {(~ok).sum()}, near-copies of test pictures removed {((mx > 0.92) & ok).sum()}, kept {keep.sum()}")
