"""For hard class pairs: which single-channel region sums (as fraction of total pool2 activity) separate the two
classes on the examples AND on distorted copies? Used only to pick candidate cues to reason about."""
import numpy as np, sys
from lib_analysis import *
W, X, Y = load()
XA, YA = aug_set(X, Y, n=8, seed=5)
def feats(X):
    p2 = forward(W, X, return_all=True)["pool2"]
    T = p2.sum((1, 2, 3))
    R = {}
    for r in range(5): R[f"row{r}"] = p2[:, :, r].sum(2)
    for c in range(5): R[f"col{c}"] = p2[:, :, :, c].sum(2)
    R["tot"] = p2.sum((2, 3))
    R["TL"] = p2[:, :, :2, :2].sum((2, 3)); R["TR"] = p2[:, :, :2, 3:].sum((2, 3)); R["BL"] = p2[:, :, 3:, :2].sum((2, 3)); R["BR"] = p2[:, :, 3:, 3:].sum((2, 3))
    R["mid"] = p2[:, :, 1:4, 1:4].sum((2, 3)); R["botC"] = p2[:, :, 3:, 1:4].sum((2, 3)); R["topC"] = p2[:, :, :2, 1:4].sum((2, 3))
    R["L"] = p2[:, :, 1:4, 0]. sum(2); R["Rt"] = p2[:, :, 1:4, 4].sum(2)
    return {k: 100 * v / T[:, None] for k, v in R.items()}
F, FA = feats(X), feats(XA)
pairs = [tuple(int(t) for t in s.split(",")) for s in sys.argv[1:]]
for a, b in pairs:
    rows = []
    for k in F:
        for ch in range(32):
            va, vb = F[k][Y == a, ch], F[k][Y == b, ch]
            wa, wb = FA[k][YA == a, ch], FA[k][YA == b, ch]
            gap = max(va.min() - vb.max(), vb.min() - va.max())
            # robust gap on augmented: 10th/90th percentiles
            g2 = max(np.percentile(wa, 10) - np.percentile(wb, 90), np.percentile(wb, 10) - np.percentile(wa, 90))
            scale = max(va.mean(), vb.mean()) + 1e-6
            rows.append((min(gap, g2) / scale, k, ch, va.mean(), vb.mean(), gap, g2))
    rows.sort(reverse=True)
    print(f"=== pair {a} vs {b}: top separating (region, channel): mean{a}, mean{b}, gap_examples, gap_aug")
    for s, k, ch, ma, mb, g, g2 in rows[:14]:
        print(f"   {k:5s} ch{ch:2d}  {ma:5.2f} {mb:5.2f}  gap {g:5.2f} aug {g2:5.2f}  rel {s:4.2f}")
