"""Compare unit ranges (as % of T) between the photo examples (P: min/mean/max) and my synthetic drawings (S: 5..95 pct) for chosen classes."""
import numpy as np, sys
from lib_analysis import *
from synth import synth_set
import edit as E
W, X, Y = load()
new = E.edit(W)
XS, YS = synth_set(40, seed=3)
def U(X):
    F = forward(new, X, return_all=True)["fc1"][:, 128:]
    return 100 * F / F[:, [E.UNIT_NAMES.index("T")]]
A, B = U(X), U(XS)
cls = [int(c) for c in sys.argv[1].split(",")]
sel = sys.argv[2:] or E.UNIT_NAMES
print(f"{'':10s}" + "".join(f"   P{c}       S{c}     " for c in cls))
for n in sel:
    j = E.UNIT_NAMES.index(n)
    print(f"{n:10s}" + "".join(f" {A[Y == c, j].min():2.0f}/{A[Y == c, j].mean():2.0f}/{A[Y == c, j].max():2.0f}  {np.percentile(B[YS == c, j], 5):2.0f}..{np.percentile(B[YS == c, j], 95):2.0f}  |" for c in cls))
