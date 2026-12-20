"""Per-layer concentration of FFN activity on Farsi: how many units carry X% of the 'score mass'.
score_j = E[max(a_j,0)] * ||fc2[:, j]||, with E[a+] = (mean_abs + mean_act)/2."""
import numpy as np, torch
from safetensors import safe_open
fa = np.load("stats/fa_practice.npz")
out = {}
with safe_open("model/model.safetensors", framework="pt") as f:
    for part in ("encoder", "decoder"):
        for i in range(32):
            w = f.get_tensor(f"model.{part}.layers.{i}.fc2.weight").float()
            cn = w.norm(dim=0).numpy()
            ma, mm, fr = fa[f"{part}.{i}.ffn.mean_abs"], fa[f"{part}.{i}.ffn.mean_act"], fa[f"{part}.{i}.ffn.fire_rate"]
            pos = (ma + mm) / 2; neg = (ma - mm) / 2
            s = pos * cn
            o = np.sort(s)[::-1]; c = np.cumsum(o) / o.sum()
            n = [int(np.searchsorted(c, q)) + 1 for q in (0.5, 0.8, 0.9, 0.95, 0.99)]
            comp = np.linalg.norm(w.numpy() @ mm)
            print(f"{part}.{i:<2d} n50/80/90/95/99 {n}  sum_pos_score {s.sum():8.2f} sum_neg_score {(neg*cn).sum():8.2f} "
                  f"fire>0.5: {(fr>0.5).sum():4d} fire<0.001: {(fr<0.001).sum():4d} |full mean out| {comp:.2f}")
            out[f"{part}.{i}.colnorm"] = cn
np.savez("colnorms.npz", **out)
