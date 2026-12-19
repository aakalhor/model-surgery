"""Per-class min/mean/max of each hand-built unit (as % of T), on the examples and (second line) 5-95 percentile on distorted copies."""
import numpy as np, sys
from lib_analysis import *
import edit as E
W, X, Y = load()
new = E.edit(W)
XA, YA = aug_set(X, Y, n=12, seed=21)
def U(X):
    F = forward(new, X, return_all=True)["fc1"][:, 128:]
    return 100 * F / F[:, [E.UNIT_NAMES.index("T")]]
A, B = U(X), U(XA)
sel = sys.argv[1:] or E.UNIT_NAMES
print(f"{'':9s}" + "".join(f"{c:>10d}" for c in range(10)))
for n in sel:
    j = E.UNIT_NAMES.index(n)
    print(f"{n:9s}" + "".join(f" {A[Y == c, j].min():2.0f}/{A[Y == c, j].mean():2.0f}/{A[Y == c, j].max():2.0f} " for c in range(10)))
    print(f"{'  aug':9s}" + "".join(f"  {np.percentile(B[YA == c, j], 5):2.0f}..{np.percentile(B[YA == c, j], 95):2.0f}  " for c in range(10)))
