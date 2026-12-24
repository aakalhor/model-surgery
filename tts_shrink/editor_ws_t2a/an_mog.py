"""Analysis of the palette: rank-dimension norms and component norms (weights only)."""
import numpy as np, torch
from safetensors import safe_open
np.set_printoptions(precision=3, suppress=True, linewidth=200)
fa = dict(np.load("stats/practice_fa.npz"))
with safe_open("model/fixed_state.safetensors", framework="pt") as f:
    lm = f.get_tensor("mog_head.low_mat").float()        # (1024 comp, 256, 64)
    pm = f.get_tensor("mog_head.proj_mus.weight").float()  # (65536, 1024)
    pl = f.get_tensor("mog_head.proj_logits.weight").float()
    print("dtype", f.get_tensor("mog_head.low_mat").dtype)
r_norm = lm.pow(2).sum((0, 1)).sqrt().numpy()
print("low_mat rank-dim norms:", r_norm)
rn = pm.norm(dim=1)
a = rn.view(1024, 64); b = rn.view(64, 1024)
print("proj_mus as (comp,rank): var across rank-mean", a.mean(0).std().item(), "across comp-mean", a.mean(1).std().item())
print("proj_mus as (rank,comp): var across rank-mean", b.mean(1).std().item(), "across comp-mean", b.mean(0).std().item())
print("per-rank proj norm (comp,rank layout):", a.pow(2).sum(0).sqrt().numpy())
c = fa["mog.component.count"]
cn = lm.pow(2).sum((1, 2)).sqrt().numpy()
print("component low_mat norm: used", cn[c > 0].mean(), "unused", cn[c == 0].mean())
print("logit row norm: used", pl.norm(dim=1)[c > 0].mean().item(), "unused", pl.norm(dim=1)[torch.tensor(c == 0)].mean().item())
others = sum(dict(np.load(f"stats/contrast_{n}.npz"))["mog.component.count"] for n in ("en_us", "tr_tr", "hi_in"))
print("union used any language:", int(((c + others) > 0).sum()), " fa>=2:", int((c >= 2).sum()))
# per-rank energy using per-component singular structure: is rank dim order meaningful?
sv = torch.linalg.svdvals(lm[:8])
print("singular values of first comps' low_mat (first 8 comps, top/bottom):", sv[:, :4].numpy(), sv[:, -4:].numpy())
print("column norms comp0:", lm[0].norm(dim=0).numpy())
