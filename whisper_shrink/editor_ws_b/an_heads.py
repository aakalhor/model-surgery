"""Print per-layer head out_norm / entropy (Farsi) and FFN unit activity summaries."""
import numpy as np
fa = dict(np.load("stats/fa_practice.npz"))
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for part, kinds in (("encoder", ["self"]), ("decoder", ["self", "cross"])):
    for kind in kinds:
        print("==", part, kind, "out_norm sorted per layer (sum) | entropy min..max")
        for i in range(32):
            n = fa[f"{part}.{i}.{kind}.head.out_norm"]; e = fa[f"{part}.{i}.{kind}.head.entropy"]
            print(f"{i:2d} sum {n.sum():7.2f} ", np.sort(n), f" ent {e.min():.2f}..{e.max():.2f}")
print("== ffn: mean_abs quantiles, |mean_act| sum")
for part in ("encoder", "decoder"):
    for i in range(32):
        ma = fa[f"{part}.{i}.ffn.mean_abs"]; m = fa[f"{part}.{i}.ffn.mean_act"]; p = fa[f"{part}.{i}.ffn.fire_rate"]
        print(part, i, "mean_abs q50/90/99/max", np.quantile(ma, [.5, .9, .99, 1]), "fire>0.05:", int((p > .05).sum()), "fire>0.5:", int((p > .5).sum()))
