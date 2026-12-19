# check: evaluate the hand-written head on the 50 photos and on synthetic drawings (validation only, no fitting)
import numpy as np, sys
from numpy_forward import forward
from synth import make_set
import edit as E
np.set_printoptions(linewidth=250, precision=0, suppress=True)
base = dict(np.load("base_weights.npz")); new = E.edit(base)
pe = np.load("persian_examples.npz"); m = np.load("mnist_sample.npz")
def conf(L, y):
    C = np.zeros((10, 10), int)
    for p, t in zip(L.argmax(1), y): C[t, p] += 1
    return C
L = forward(new, pe["x"]/255.0, return_all=True)["persian_logits"]
print("50 photos acc", (L.argmax(1)==pe["y"]).mean()); print(conf(L, pe["y"]))
if "-v" in sys.argv:
    for i in range(50):
        s = np.sort(L[i]); t = pe["y"][i]
        print(t, i % 5, "pred", L[i].argmax(), "own %.0f best-other %.0f" % (L[i, t], np.delete(L[i], t).max()), L[i])
X, Y = make_set(100, 7)
Ls = forward(new, X, return_all=True)["persian_logits"]
print("synthetic acc", (Ls.argmax(1)==Y).mean()); print(conf(Ls, Y))
eo = forward(new, m["x"]/255.0, return_all=True)
print("english acc", (eo["english_logits"].argmax(1)==m["y"]).mean(), "base", (forward(base, m["x"]/255.0).argmax(1)==m["y"]).mean())
