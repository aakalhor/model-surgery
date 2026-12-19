# analysis 11: per-term contribution of one class's hand-written head row, averaged over each class (R = photos, S = synthetic)
import numpy as np, sys
from numpy_forward import forward
from synth import make_set
import edit as E
W = E.edit(dict(np.load("base_weights.npz"))); pe = np.load("persian_examples.npz")
f = forward(W, pe["x"]/255.0, return_all=True)["fc1"]
X, Y = make_set(60, 5); fs = forward(W, X, return_all=True)["fc1"]
c = int(sys.argv[1]); cl = [int(v) for v in sys.argv[2].split(",")]
print("head row for class", c, " columns = contribution on classes", cl, " (R then S)")
tot = np.zeros((2, len(cl)))
for u, w in sorted(E.HEAD[c].items(), key=lambda kv: -kv[1]):
    r = [w * f[pe["y"] == d, u].mean() for d in cl]; s = [w * fs[Y == d, u].mean() for d in cl]
    tot += [r, s]
    print("u%3d w%+d  R " % (u, w) + " ".join("%6.1f" % v for v in r) + "   S " + " ".join("%6.1f" % v for v in s))
print("TOTAL      R " + " ".join("%6.1f" % v for v in tot[0]) + "   S " + " ".join("%6.1f" % v for v in tot[1]))
