"""Diagnostic: for drawn samples of true class t, show how much each feature channel (and the
English-logit terms / bias) contributes to the logit of class t and of a rival class p.
Usage: python explain.py t p [seed]"""
import sys
import numpy as np
import numpy_forward as nf
from tools import load_base
from persian_draw import sample
from edit import edit, CH

t, p = int(sys.argv[1]), int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
base = load_base()
w = edit(base)
H = base["fc1.weight"].shape[0]
X = sample(t, 40, seed=seed)
o = nf.forward(w, X, return_all=True)
f = o["fc1"]
P = o["persian_logits"].argmax(1)
print(f"true {t}: predicted counts", np.bincount(P, minlength=10))
for c in (t, p):
    Wc = w["persian.W"][c]
    parts = {"old fc1 (English terms)": (f[:, :H] * Wc[:H]).sum(1)}
    for j, ch in enumerate(CH):
        sl = slice(H + j * 25, H + (j + 1) * 25)
        parts[ch] = (f[:, sl] * Wc[sl]).sum(1)
    parts["bias"] = np.full(len(X), w["persian.b"][c])
    tot = sum(parts.values())
    print(f"logit[{c}] mean {tot.mean():.2f}: " + ", ".join(f"{k} {v.mean():+.2f}" for k, v in parts.items()))
