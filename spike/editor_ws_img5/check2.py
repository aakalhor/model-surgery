# check2: accuracy of the final head on several independent synthetic draws + margins summary on the 50 photos
import numpy as np
from numpy_forward import forward
from synth import make_set
import edit as E
new = E.edit(dict(np.load("base_weights.npz"))); pe = np.load("persian_examples.npz")
for seed in (11, 12, 13):
    X, Y = make_set(100, seed)
    L = forward(new, X, return_all=True)["persian_logits"]
    print("synthetic seed", seed, "acc %.3f" % (L.argmax(1) == Y).mean(), "per class", [(L[Y == d].argmax(1) == d).mean().round(2) for d in range(10)])
L = forward(new, pe["x"]/255.0, return_all=True)["persian_logits"]
mar = np.array([L[i, t] - np.delete(L[i], t).max() for i, t in enumerate(pe["y"])])
print("photos acc %.2f; margins per class (min/median):" % (L.argmax(1) == pe["y"]).mean())
for d in range(10): print("  ", d, "%.0f / %.0f" % (mar[pe["y"] == d].min(), np.median(mar[pe["y"] == d])))
