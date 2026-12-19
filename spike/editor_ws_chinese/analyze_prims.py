"""Table of candidate hand-defined primitives (region sums of oriented pool2 maps), per class, as a fraction of total."""
import numpy as np, sys
from lib_analysis import *
W, X, Y = load()
if len(sys.argv) > 1 and sys.argv[1] == "aug":
    X, Y = aug_set(X, Y, n=10, seed=3)
p2 = forward(W, X, return_all=True)["pool2"]
H = p2[:, [14, 19]].sum(1); V = p2[:, [0, 25, 11]].sum(1); S = p2[:, [20, 13, 24]].sum(1); B = p2[:, [7, 31, 18]].sum(1)
A = H + V + S + B
T = A.sum((1, 2))
P = {}
for r in range(5): P[f"Hr{r}"] = H[:, r].sum(1)
for c in range(5): P[f"Vc{c}"] = V[:, :, c].sum(1)
for c in range(5): P[f"Ac{c}"] = A[:, :, c].sum(1)
for r in range(5): P[f"Ar{r}"] = A[:, r].sum(1)
P["Htot"] = H.sum((1, 2)); P["Vtot"] = V.sum((1, 2)); P["Stot"] = S.sum((1, 2)); P["Btot"] = B.sum((1, 2))
P["Vmid"] = V[:, 1:4, 1:4].sum((1, 2))
P["VL"] = V[:, 1:4, 0].sum(1); P["VR"] = V[:, 1:4, 4].sum(1)
P["Hbl"] = H[:, 4, 0:2].sum(1); P["Hbr"] = H[:, 4, 3:5].sum(1); P["Htl"] = H[:, 0:2, 0:2].sum((1, 2)); P["Htr"] = H[:, 0:2, 3:5].sum((1, 2))
P["Sll"] = S[:, 2:5, 0:2].sum((1, 2)); P["Blr"] = B[:, 2:5, 3:5].sum((1, 2)); P["Slr"] = S[:, 2:5, 3:5].sum((1, 2)); P["Bll"] = B[:, 2:5, 0:2].sum((1, 2))
P["Vtopc"] = V[:, 0:2, 1:4].sum((1, 2)); P["Vbotc"] = V[:, 3:5, 1:4].sum((1, 2))
print("T (total) per class mean:", [round(float(T[Y == c].mean())) for c in range(10)], "min", [round(float(T[Y == c].min())) for c in range(10)])
print("values = 100 * primitive / T ; shown as min/mean/max over the class's examples")
print(f"{'':6s}" + "".join(f"{c:>12d}" for c in range(10)))
for k, v in P.items():
    f = 100 * v / T
    print(f"{k:6s}" + "".join(f"  {f[Y == c].min():3.0f}/{f[Y == c].mean():2.0f}/{f[Y == c].max():3.0f}" for c in range(10)))
