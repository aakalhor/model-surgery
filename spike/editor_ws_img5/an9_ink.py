# analysis 9: INK map (sum of all 32 pool2 channels) per example, for chosen classes; + synthetic mean of chosen cells
import numpy as np, sys
from numpy_forward import forward
from synth import make_set
W = dict(np.load("base_weights.npz")); pe = np.load("persian_examples.npz")
ink = forward(W, pe["x"]/255.0, return_all=True)["pool2"].sum(1)
X, Y = make_set(60, 5); inks = forward(W, X, return_all=True)["pool2"].sum(1)
for d in [int(c) for c in sys.argv[1].split(",")]:
    print("digit", d, "  five real examples side by side, then synthetic mean, synthetic sd")
    idx = np.where(pe["y"] == d)[0]
    for r in range(5):
        print("   " + "  |  ".join(" ".join("%3.0f" % v for v in ink[i, r]) for i in idx) + "  || " + " ".join("%3.0f" % v for v in inks[Y == d].mean(0)[r]) + "  | " + " ".join("%3.0f" % v for v in inks[Y == d].std(0)[r]))
