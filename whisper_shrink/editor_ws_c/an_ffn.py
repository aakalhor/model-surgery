"""Per-layer FFN unit statistics: how concentrated is the activity on Farsi?"""
import numpy as np
from safetensors import safe_open
fa = dict(np.load("stats/fa_practice.npz"))
f = safe_open("model/model.safetensors", framework="np")
print("layer  fire: med  p90  max | #fire<1e-3 #fire<1e-2 | absmass kept by top 50/25/12/6% | var-score mass 50/25/12/6% | comp-all norm")
for part in ("encoder", "decoder"):
    for i in range(32):
        p = fa[f"{part}.{i}.ffn.fire_rate"].astype(np.float64)
        ab = fa[f"{part}.{i}.ffn.mean_abs"].astype(np.float64)
        ac = fa[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
        w2 = f.get_tensor(f"model.{part}.layers.{i}.fc2.weight").astype(np.float32)
        n2 = np.linalg.norm(w2, axis=0).astype(np.float64)
        sA = ab * n2
        pos = (ab + ac) / 2
        sB = n2**2 * pos**2 * (1 / np.maximum(p, 1e-4) - 1).clip(0)
        def mass(s):
            o = np.sort(s)[::-1]; c = np.cumsum(o) / o.sum()
            return " ".join(f"{c[int(5120*q)-1]:.2f}" for q in (.5, .25, .125, .0625))
        comp = np.linalg.norm(w2.astype(np.float64) @ ac)
        print(f"{part[:3]}.{i:<2d} {np.median(p):.4f} {np.quantile(p,.9):.3f} {p.max():.2f} | {(p<1e-3).sum():4d} {(p<1e-2).sum():4d} | {mass(sA)} | {mass(sB)} | {comp:.2f}  neg-med {np.median((ab-ac)/2):.3f} pos-med {np.median(pos):.4f}")
