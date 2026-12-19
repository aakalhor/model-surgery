# analysis 10: per pool2 channel, summed over a region (rows r0..r1, cols c0..c1), per example for chosen classes
import numpy as np, sys
from numpy_forward import forward
from synth import make_set
W = dict(np.load("base_weights.npz")); pe = np.load("persian_examples.npz")
r0, r1, c0, c1 = [int(v) for v in sys.argv[2].split(",")]
p = forward(W, pe["x"]/255.0, return_all=True)["pool2"][:, :, r0:r1+1, c0:c1+1].sum((2, 3))
X, Y = make_set(60, 5); ps = forward(W, X, return_all=True)["pool2"][:, :, r0:r1+1, c0:c1+1].sum((2, 3))
cl = [int(c) for c in sys.argv[1].split(",")]
for ch in range(32):
    print("ch%2d " % ch + " | ".join(" ".join("%3.0f" % v for v in p[pe["y"] == d, ch]) + " (S %4.1f±%3.1f)" % (ps[Y == d, ch].mean(), ps[Y == d, ch].std()) for d in cl))
