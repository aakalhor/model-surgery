"""Per-block head output norms (Farsi), sorted, to see how concentrated attention work is."""
import numpy as np
fa = dict(np.load("stats/fa_practice.npz"))
np.set_printoptions(linewidth=250, precision=2, suppress=True)
for part, kinds in (("encoder", ("self",)), ("decoder", ("self", "cross"))):
    for kind in kinds:
        print(part, kind, " sorted out_norm per layer (desc) | entropy min/med/max")
        for i in range(32):
            n = fa[f"{part}.{i}.{kind}.head.out_norm"]; e = fa[f"{part}.{i}.{kind}.head.entropy"]
            print(f"{i:2d}", np.sort(n)[::-1], f"| {e.min():.2f} {np.median(e):.2f} {e.max():.2f}")
