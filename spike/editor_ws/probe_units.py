"""Probe existing units with drawn stroke primitives (Network-Dissection-style) and with MNIST.
Prints, for each conv2 channel and fc1 unit, which primitives drive it most, plus each fc1
unit's English-class vote (fc2 column)."""
import numpy as np
from tools import load_base, load_mnist, fwd, render, preprocess, arc, bez, save_grid

np.set_printoptions(precision=2, suppress=True, linewidth=150)


def prim(name):
    P = {
        "vert": [[(0.5, 0.05), (0.5, 0.95)]],
        "horiz": [[(0.05, 0.5), (0.95, 0.5)]],
        "diag/": [[(0.1, 0.9), (0.9, 0.1)]],
        "diag\\": [[(0.1, 0.1), (0.9, 0.9)]],
        "V": [[(0.15, 0.05), (0.5, 0.95), (0.85, 0.05)]],
        "Lambda": [[(0.15, 0.95), (0.5, 0.05), (0.85, 0.95)]],
        "circle": [arc(0.5, 0.5, 0.4, 0.4, 0, 360, 40)],
        "small_loop_top": [arc(0.5, 0.25, 0.2, 0.2, 0, 360, 30), [(0.5, 0.95), (0.5, 0.96)]],
        "cup_U": [arc(0.5, 0.3, 0.4, 0.5, 0, 180)],
        "cap_n": [arc(0.5, 0.7, 0.4, 0.5, 180, 360)],
        "C_left_open_right": [arc(0.5, 0.5, 0.4, 0.45, 60, 300)],
        "C_open_left": [arc(0.5, 0.5, 0.4, 0.45, -120, 120)],
        "top_bar": [[(0.1, 0.1), (0.9, 0.1)], [(0.5, 0.95), (0.5, 0.96)]],
        "bottom_bar": [[(0.1, 0.9), (0.9, 0.9)], [(0.5, 0.05), (0.5, 0.06)]],
        "Gamma(7-like)": [[(0.15, 0.08), (0.75, 0.08), (0.45, 0.95)]],
        "mirror7": [[(0.85, 0.08), (0.25, 0.08), (0.55, 0.95)]],
        "stem_hookTR": [bez((0.8, 0.05), (0.58, 0.32), (0.38, 0.12)) + [(0.4, 0.95)]],
        "stem_hookTL": [bez((0.2, 0.32), (0.22, 0.05), (0.62, 0.08)) + [(0.58, 0.95)]],
    }
    if name == "blob":
        return preprocess(render([], 0.1, [(0.5, 0.5, 0.05)]))
    return preprocess(render(P[name], 0.11))


NAMES = ["vert", "horiz", "diag/", "diag\\", "V", "Lambda", "circle", "small_loop_top", "cup_U",
         "cap_n", "C_left_open_right", "C_open_left", "top_bar", "bottom_bar", "Gamma(7-like)",
         "mirror7", "stem_hookTR", "stem_hookTL", "blob"]


if __name__ == "__main__":
    w = load_base()
    imgs = np.array([prim(n) for n in NAMES])
    save_grid(imgs, "viz_primitives.png", ncol=10, scale=4)
    o = fwd(w, imgs)
    x, y = load_mnist()
    om = fwd(w, x)
    # conv2 channels: mean pooled activation per primitive, normalised by MNIST mean
    c2 = o["pool2"].mean(axis=(2, 3))  # (P, 32)
    c2m = om["pool2"].mean(axis=(0, 2, 3)) + 1e-6
    print("=== conv2 channels: top primitives (ratio to MNIST mean) ===")
    for c in range(32):
        r = c2[:, c] / c2m[c]
        top = np.argsort(-r)[:4]
        cls = np.array([om["pool2"][y == k, c].mean() for k in range(10)])
        print(f"ch{c:2d} mnist_mean={c2m[c]:.2f} top:", ", ".join(f"{NAMES[t]}({r[t]:.1f})" for t in top),
              "| best mnist cls", np.argsort(-cls)[:2])
    print("=== fc1 units ===")
    f = o["fc1"]
    fm = om["fc1"]
    W2 = w["fc2.weight"]
    for u in range(128):
        act = (fm[:, u] > 0).mean()
        if act == 0:
            print(f"u{u:3d} DEAD on MNIST; prim max={f[:, u].max():.2f}")
            continue
        cls = np.array([fm[y == k, u].mean() for k in range(10)])
        r = f[:, u] / (fm[:, u].mean() + 1e-6)
        top = np.argsort(-r)[:3]
        print(f"u{u:3d} act={act:.2f} mnist-best={np.argsort(-cls)[:2]} votes+={np.argsort(-W2[:, u])[:2]} "
              f"votes-={np.argsort(W2[:, u])[:1]} prims:", ", ".join(f"{NAMES[t]}({r[t]:.1f})" for t in top))
    print("English preds on primitives:")
    for n, p in zip(NAMES, o["english_logits"].argmax(1)):
        print(f"  {n}: {p}")
