"""Evaluate edit.py: the 50 examples, distorted copies of them, score table. (Analysis only.)"""
import numpy as np, sys
from lib_analysis import *
import importlib, edit as E
W, X, Y = load()
new = E.edit(W)
def run(X):
    o = forward(new, X, return_all=True)
    return o["new_logits"], o["fc1"]
L, F = run(X)
T = F[:, 128 + E.UNIT_NAMES.index("T")]
np.set_printoptions(precision=0, suppress=True, linewidth=250)
pred = L.argmax(1)
print("examples acc:", (pred == Y).mean())
if "full" in sys.argv or "mean" in sys.argv: print("mean score/T*100 (rows: true class, cols: score for class):")
S = 100 * L / T[:, None]
for c in range(10):
    if "full" in sys.argv or "mean" in sys.argv: print(c, " ".join(f"{v:6.1f}" for v in S[Y == c].mean(0)), "  preds:", list(pred[Y == c]),
          " margin(min):", round(float((S[Y == c][:, c] - np.delete(S[Y == c], c, 1).max(1)).min()), 1))
if "full" in sys.argv:
    for i in range(50):
        print(Y[i], i % 5, " ".join(f"{v:6.1f}" for v in S[i]))
XA, YA = aug_set(X, Y, n=20, seed=11)
LA, _ = run(XA)
pa = LA.argmax(1)
print("augmented acc:", (pa == YA).mean())
print(confusion(pa, YA))
from synth import synth_set
XS, YS = synth_set(40, seed=7)
LS, _ = run(XS)
ps = LS.argmax(1)
print("my synthetic drawings acc:", (ps == YS).mean())
print(confusion(ps, YS))

TS = run(XS)[1][:, 128 + E.UNIT_NAMES.index("T")]
SS = 100 * LS / TS[:, None]
if "mean" in sys.argv or "full" in sys.argv:
    print("synthetic: mean score table")
    for c in range(10):
        print(c, " ".join(f"{v:6.1f}" for v in SS[YS == c].mean(0)))
