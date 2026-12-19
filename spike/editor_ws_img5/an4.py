# analysis 4: per-unit class means, real 5-example photos (R) vs my synthetic drawings (S), side by side
import numpy as np
from numpy_forward import forward
from synth import make_set
W = dict(np.load("base_weights.npz"))
m = np.load("mnist_sample.npz"); pe = np.load("persian_examples.npz")
f = forward(W, pe["x"]/255.0, return_all=True)["fc1"]
X, Y = make_set(40, 0)
fs = forward(W, X, return_all=True)["fc1"]
em = forward(W, m["x"]/255.0, return_all=True)["fc1"]
live = np.where((em>0).mean(0)>=0.01)[0]
for u in live:
    mean = [f[pe["y"]==d,u].mean() for d in range(10)]
    sm = [fs[Y==d,u].mean() for d in range(10)]
    print("%3d R|"%u, " ".join("%4.1f"%v for v in mean), " S|", " ".join("%4.1f"%v for v in sm))
