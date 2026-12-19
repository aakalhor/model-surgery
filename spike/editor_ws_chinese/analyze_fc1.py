"""How do the 128 existing fc1 units respond to each Chinese class? Find class-selective units.
Also (reference only, no weights kept): leave-one-out accuracy of the prototype baseline."""
import numpy as np
from numpy_forward import forward
W = dict(np.load("base_weights.npz"))
d = np.load("examples.npz"); X = d["x"].astype(np.float32) / 255.0; Y = d["y"]
o = forward(W, X, return_all=True); F = o["fc1"]
print("english argmax per class:", [list(o["english_logits"][Y == c].argmax(1)) for c in range(10)])
mn = np.stack([F[Y == c].min(0) for c in range(10)]); mx = np.stack([F[Y == c].max(0) for c in range(10)]); me = np.stack([F[Y == c].mean(0) for c in range(10)])
np.set_printoptions(precision=1, suppress=True, linewidth=250)
print("units alive on chinese:", (mx.max(0) > 0.5).sum())
for c in range(10):
    others = [k for k in range(10) if k != c]
    # selective: min in class clearly above the max of every other class's examples
    margin = mn[c] - mx[others].max(0)
    best = np.argsort(-margin)[:6]
    print(f"class {c}: best 'all-5 above everything else' units:", [(int(u), round(float(mn[c, u]), 1), round(float(mx[others][:, u].max()), 1)) for u in best])
    # units ON for this class in all 5 and OFF (max<0.3) for at least 6 other classes
    cand = [(int(u), round(float(mn[c, u]), 1), [k for k in others if mx[k, u] > 0.5 * mn[c, u]]) for u in range(128) if mn[c, u] > 1.0]
    cand.sort(key=lambda t: len(t[2]))
    print("   on-in-all-5 units with fewest confusable classes:", cand[:8])
# reference LOO prototype (cosine) baseline
acc = 0
for i in range(50):
    m = np.ones(50, bool); m[i] = False
    P = np.stack([F[m & (Y == c)].mean(0) for c in range(10)])
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    acc += (P @ F[i]).argmax() == Y[i]
print("LOO prototype-cosine baseline on the 50 (reference only):", acc / 50)
