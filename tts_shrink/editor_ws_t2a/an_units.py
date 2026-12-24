"""Analysis: per-layer concentration of MLP unit importance.
score_j = std_j * ||W_down[:, j]||  (what is lost after mean compensation).
Prints the share of total squared score retained when keeping the top 75/50/33/25/12% units,
and the mean-only term (mean_act*norm) share for reference."""
import sys, numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, "tools")
from weights import _mlp, F
from activity import LAYERS, load
fa = load()
out = {}
with safe_open(str(F), framework="pt") as f:
    for part, n in LAYERS:
        for i in range(n):
            wd = f.get_tensor(_mlp(part, i)[2]).float().norm(dim=0).numpy()
            std = fa[f"{part}.{i}.mlp.std"]; ma = fa[f"{part}.{i}.mlp.mean_act"]; mab = fa[f"{part}.{i}.mlp.mean_abs"]
            s = (std * wd) ** 2
            o = np.sort(s)[::-1]; c = np.cumsum(o) / o.sum()
            N = len(s)
            print(f"{part}.{i:<2d} N={N} var-share kept@75/50/33/25/12%: " + " ".join(f"{c[int(N*p)-1]:.3f}" for p in (.75,.5,.33,.25,.125))
                  + f" | sum(std*wd)={np.sqrt(s).sum():8.1f} meanterm={np.abs(ma*wd).sum():8.1f} dead(fire<.01)={(fa[f'{part}.{i}.mlp.fire_rate']<0.01).sum()} std<1e-3: {(std<1e-3).sum()}")
            out[f"{part}.{i}"] = np.sqrt(s)
np.savez("an_scores.npz", **out)
