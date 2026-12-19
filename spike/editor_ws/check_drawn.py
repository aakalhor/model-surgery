"""Sanity check of the hand-written head on my own drawn Persian digits (NOT real data; my
drawings come from the same text descriptions, so this only checks that the rules do what I
intended). Prints a confusion matrix and the mean per-class logits."""
import sys
import numpy as np
import numpy_forward as nf
from tools import load_base, save_grid
from persian_draw import dataset
from edit import edit

np.set_printoptions(precision=1, suppress=True, linewidth=160)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
w = edit(load_base())
X, Y = dataset(40, seed=seed)
L = nf.forward(w, X, return_all=True)["persian_logits"]
P = L.argmax(1)
print("drawn-set accuracy:", (P == Y).mean())
C = np.zeros((10, 10), int)
for t, p in zip(Y, P):
    C[t, p] += 1
print("confusion (rows=true, cols=pred)\n", C)
print("mean logits per true class:")
for c in range(10):
    print(c, L[Y == c].mean(0))
bad = np.where(P != Y)[0][:30]
if len(bad):
    save_grid(X[bad], "viz_errors.png", ncol=10, scale=4)
    print("errors (true->pred):", [(int(Y[i]), int(P[i])) for i in bad])
