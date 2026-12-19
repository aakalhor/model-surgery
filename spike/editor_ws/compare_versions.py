"""Compare edit versions on drawn digits split by pen thickness (thin / medium / thick)."""
import sys, importlib
import numpy as np
import numpy_forward as nf
from tools import load_base
from persian_draw import dataset

base = load_base()
for mod in sys.argv[1:]:
    m = importlib.import_module(mod)
    w = m.edit(base)
    res = []
    for pr in [(0.06, 0.09), (0.09, 0.13), (0.13, 0.18)]:
        accs = []
        for seed in (21, 22):
            X, Y = dataset(30, seed=seed, pen_range=pr)
            P = nf.forward(w, X, return_all=True)["persian_logits"].argmax(1)
            accs.append((P == Y).mean())
            percls = [(P[Y == c] == c).mean() for c in range(10)]
        res.append(f"pen{pr}: {np.mean(accs):.3f} percls(last) {np.round(percls, 2).tolist()}")
    print(mod, "\n  " + "\n  ".join(res))
