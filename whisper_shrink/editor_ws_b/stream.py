"""Rough residual-stream norm per layer from the stats: s_l^2 = s_0^2 + sum_{k<l} (sum_h out_norm_h^2 + ffn_std^2),
with s_0 = embedding norm (decoder: token+position ~0.8; encoder: position 25.3 + conv output, taken as 25.3).
rel write of a layer = its write / s_l.  Saves stream.npz."""
import numpy as np, lib
f = lib.fa()
g = dict(np.load("gstd.npz"))
out = {}
for part, s0 in (("encoder", 25.3), ("decoder", 0.8)):
    s2 = s0 ** 2
    for i in range(32):
        out[f"{part}.{i}"] = np.sqrt(s2)
        a = (f[f"{part}.{i}.self.head.out_norm"] ** 2).sum()
        c = (f[f"{part}.{i}.cross.head.out_norm"] ** 2).sum() if part == "decoder" else 0.0
        e = ((g[f"{part}.{i}"] * lib.w2norm(part, i)) ** 2).sum()
        print(f"{part}.{i:<2d} stream~{np.sqrt(s2):6.2f}  self {np.sqrt(a):5.2f} cross {np.sqrt(c):5.2f} ffn {np.sqrt(e):5.2f}   rel: self {np.sqrt(a/s2):.3f} cross {np.sqrt(c/s2):.3f} ffn {np.sqrt(e/s2):.3f}  layer {np.sqrt((a+c+e)/s2):.3f}")
        s2 += a + c + e
np.savez("stream.npz", **out)
