"""Show oriented pool2 maps (grouped channels) for the 50 examples, per class."""
import numpy as np, sys
from numpy_forward import forward
W = dict(np.load("base_weights.npz"))
d = np.load("examples.npz"); X = d["x"].astype(np.float32) / 255.0; Y = d["y"]
p2 = forward(W, X, return_all=True)["pool2"]
G = {"H": [14, 19, 30], "V": [0, 11, 25], "/": [20, 8, 13], "\\": [7, 31, 18]}
np.set_printoptions(precision=1, suppress=True, linewidth=250)
mode = sys.argv[1] if len(sys.argv) > 1 else "mean"
for c in range(10):
    idx = np.where(Y == c)[0]
    print(f"===== class {c}  (cols: H | V | / | \\)  {mode}")
    maps = [p2[idx][:, G[g]].sum(1) for g in G]  # each 5,5,5
    if mode == "mean":
        ms = [m.mean(0) for m in maps]
        for r in range(5):
            print("   ".join(" ".join(f"{v:5.1f}" for v in m[r]) for m in ms))
    else:
        for e in range(5):
            print(f"  -- ex{e}")
            for r in range(5):
                print("   ".join(" ".join(f"{v:5.1f}" for v in m[e, r]) for m in maps))
