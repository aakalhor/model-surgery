"""check: verify edit.py output (English accuracy unchanged, new head shape, accuracy on the 50 examples)."""
import numpy as np
from numpy_forward import forward
from edit import edit
base = dict(np.load("base_weights.npz")); new = edit(base)
M = np.load("mnist_sample.npz"); mx, my = M["x"] / 255.0, M["y"]
a0 = (forward(base, mx).argmax(1) == my).mean()
out = forward(new, mx, return_all=True)
a1 = (out["english_logits"].argmax(1) == my).mean()
print("English acc on mnist_sample: base %.4f  edited %.4f" % (a0, a1))
print("max |english logit change|", np.abs(out["english_logits"] - forward(base, mx)).max())
print("new_logits shape", out["new_logits"].shape)
E = np.load("examples.npz")
p = forward(new, E["x"] / 255.0, return_all=True)["new_logits"].argmax(1)
print("accuracy on the 50 examples: %.2f" % (p == E["y"]).mean(), " wrong:", [(int(a), int(b)) for a, b in zip(E["y"], p) if a != b])
