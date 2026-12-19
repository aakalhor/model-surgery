# analysis 1: base accuracy, English logits and predictions on the 50 Persian examples
import numpy as np
from numpy_forward import forward
np.set_printoptions(linewidth=250, precision=1, suppress=True)
W = dict(np.load("base_weights.npz"))
for k,v in W.items(): print(k, v.shape)
m = np.load("mnist_sample.npz"); pe = np.load("persian_examples.npz")
eng = forward(W, m["x"]/255.0)
print("english acc", (eng.argmax(1)==m["y"]).mean())
out = forward(W, pe["x"]/255.0, return_all=True)
L = out["english_logits"]
for d in range(10):
    idx = np.where(pe["y"]==d)[0]
    print("persian", d, "eng preds", L[idx].argmax(1))
    print(L[idx].mean(0), " (class mean logits)")
    for i in idx: print("   ", L[i])
f = out["fc1"]
print("fc1 active frac per unit:", (f>0).mean(0).round(2))
fm = out["fc1"]; em = forward(W, m["x"]/255.0, return_all=True)["fc1"]
print("mnist fc1 mean norm", np.linalg.norm(em,axis=1).mean(), "persian", np.linalg.norm(f,axis=1).mean())
print("dead on mnist:", np.where((em>0).mean(0)<0.01)[0])
