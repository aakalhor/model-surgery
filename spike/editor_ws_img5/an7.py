# analysis 7: per-example values of chosen fc1 units for chosen classes + synthetic mean/sd (to judge consistency)
import numpy as np, sys
from numpy_forward import forward
from synth import make_set
import edit as E
W = E.edit(dict(np.load("base_weights.npz"))); pe = np.load("persian_examples.npz")
f = forward(W, pe["x"]/255.0, return_all=True)["fc1"]
X, Y = make_set(60, 5); fs = forward(W, X, return_all=True)["fc1"]
classes = [int(c) for c in sys.argv[1].split(",")]
units = [int(u) for u in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(128)
for u in units:
    if fs[:, u].max() == 0 and f[:, u].max() == 0: continue
    s = "%3d " % u
    for c in classes:
        s += "| " + " ".join("%4.1f" % v for v in f[pe["y"] == c, u]) + " (S %4.1f±%3.1f) " % (fs[Y == c, u].mean(), fs[Y == c, u].std())
    print(s)
