"""Where is Farsi different from the contrast languages?  Per layer: number of FFN units whose firing rate on
Farsi is >3x (and >0.01) the mean of the other languages, and vice versa; correlation of head out_norms."""
import numpy as np, lib
f = lib.fa(); L = ("en_us", "ar_eg", "tr_tr", "hi_in", "cmn_hans_cn")
o = {l: dict(np.load(f"stats/contrast_{l}.npz")) for l in L}
for part in ("encoder", "decoder"):
    rows = []
    for i in range(32):
        k = f"{part}.{i}.ffn.fire_rate"
        om = np.mean([o[l][k] for l in L], 0)
        fa_only = int(((f[k] > 3 * om) & (f[k] > 0.01)).sum()); oth_only = int(((om > 3 * f[k]) & (om > 0.01)).sum())
        ar = o["ar_eg"][k]; en = o["en_us"][k]
        rows.append((i, fa_only, oth_only, np.corrcoef(f[k], ar)[0, 1], np.corrcoef(f[k], en)[0, 1]))
    print(part, "layer: fa-specific units, other-specific units, corr(fire fa,ar), corr(fire fa,en)")
    print(" ".join(f"{i}:{a}/{b}/{c:.2f}/{d:.2f}" for i, a, b, c, d in rows))
for part, kind in (("encoder", "self"), ("decoder", "self"), ("decoder", "cross")):
    a = np.concatenate([f[f"{part}.{i}.{kind}.head.out_norm"] for i in range(32)])
    for l in L:
        b = np.concatenate([o[l][f"{part}.{i}.{kind}.head.out_norm"] for i in range(32)])
        print(part, kind, l, "corr %.3f  mean ratio fa/other %.2f" % (np.corrcoef(a, b)[0, 1], a.mean() / b.mean()), end=" | ")
    print()
