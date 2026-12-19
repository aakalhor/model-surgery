# analysis 2: per-unit response table: Persian class (min over 5 / mean over 5) and MNIST class means
import numpy as np
from numpy_forward import forward
np.set_printoptions(linewidth=250, precision=1, suppress=True)
W = dict(np.load("base_weights.npz"))
m = np.load("mnist_sample.npz"); pe = np.load("persian_examples.npz")
f = forward(W, pe["x"]/255.0, return_all=True)["fc1"]
em = forward(W, m["x"]/255.0, return_all=True)["fc1"]
live = np.where((em>0).mean(0)>=0.01)[0]
print("unit | persian class MEAN 0..9 | persian class MIN 0..9 | mnist class mean 0..9")
for u in live:
    mean = [f[pe["y"]==d,u].mean() for d in range(10)]
    mn = [f[pe["y"]==d,u].min() for d in range(10)]
    mm = [em[m["y"]==d,u].mean() for d in range(10)]
    print("%3d |"%u, " ".join("%4.1f"%v for v in mean), "|", " ".join("%4.1f"%v for v in mn), "|", " ".join("%4.1f"%v for v in mm))
