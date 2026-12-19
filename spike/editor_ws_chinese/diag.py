"""Diagnose confusions on the distorted set: mean unit values (%T) of class a samples predicted as b vs predicted correctly."""
import numpy as np, sys
from lib_analysis import *
import edit as E
W, X, Y = load(); new = E.edit(W)
XA, YA = aug_set(X, Y, n=20, seed=11)
o = forward(new, XA, return_all=True); F = o["fc1"][:, 128:]; F = 100 * F / F[:, [0]]; L = 100 * o["new_logits"] / o["fc1"][:, [128]]
p = L.argmax(1)
a, b = int(sys.argv[1]), int(sys.argv[2])
names = sys.argv[3:]
ok, bad = (YA == a) & (p == a), (YA == a) & (p == b)
print(f"class {a}: correct n={ok.sum()}, predicted {b} n={bad.sum()};  which source examples fail:", np.bincount((np.where(bad)[0] // 20) % 5, minlength=5))
print("scores correct :", " ".join(f"{v:6.1f}" for v in L[ok].mean(0)))
print("scores confused:", " ".join(f"{v:6.1f}" for v in L[bad].mean(0)))
for n in names:
    j = E.UNIT_NAMES.index(n)
    print(f"  {n:10s} correct {F[ok, j].mean():5.1f}   confused {F[bad, j].mean():5.1f}")
