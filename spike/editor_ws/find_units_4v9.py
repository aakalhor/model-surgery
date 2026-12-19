"""Look for existing fc1 units that respond to the zigzag / backwards-3 top of Persian 4 but
not to the closed loop of 9. Candidates are then checked on independent primitives (a plain
zigzag, a backwards 3, a small loop on a stem) and on MNIST classes, to name what they detect."""
import numpy as np
import numpy_forward as nf
from tools import load_base, load_mnist, render, preprocess, bez, arc, save_grid
from persian_draw import sample

w = load_base()
f4 = nf.forward(w, np.concatenate([sample(4, 60, seed=s) for s in (31,)]), True)["fc1"]
f9 = nf.forward(w, sample(9, 60, seed=31), True)["fc1"]
f23 = nf.forward(w, np.concatenate([sample(2, 30, 31), sample(3, 30, 31)]), True)["fc1"]
sd = np.sqrt(0.5 * (f4.var(0) + f9.var(0))) + 1e-3
d = (f4.mean(0) - f9.mean(0)) / sd
order = np.argsort(-d)
x, y = load_mnist()
fm = nf.forward(w, x, True)["fc1"]
# independent primitives
P = {
    "zigzag_left": [[(0.65, 0.05), (0.3, 0.15), (0.6, 0.27), (0.3, 0.4), (0.6, 0.5), (0.6, 0.95)]],
    "backwards3_tail": [bez((0.7, 0.05), (0.1, 0.1), (0.5, 0.27)) + bez((0.5, 0.27), (0.1, 0.45), (0.6, 0.5)) + [(0.6, 0.95)]],
    "loop_on_stem": [arc(0.45, 0.28, 0.2, 0.2, 0, 360, 30), [(0.65, 0.28), (0.62, 0.95)]],
    "C_on_stem": [arc(0.5, 0.28, 0.2, 0.2, 60, 300, 30), [(0.6, 0.3), (0.6, 0.95)]],
}
imgs = np.array([preprocess(render(v, 0.11)) for v in P.values()])
save_grid(imgs, "viz_prims_4v9.png", ncol=4, scale=4)
fp = nf.forward(w, imgs, True)["fc1"]
print("unit  d(4 vs 9)  mean4  mean9  mean2/3 | prims:", list(P.keys()), "| top MNIST classes")
for u in order[:8]:
    cls = [fm[y == k, u].mean() for k in range(10)]
    print(f"u{u:3d} {d[u]:6.2f} {f4[:, u].mean():6.2f} {f9[:, u].mean():6.2f} {f23[:, u].mean():6.2f} |",
          np.round(fp[:, u], 2), "|", np.argsort(cls)[::-1][:3], np.round(np.sort(cls)[::-1][:3], 2))
