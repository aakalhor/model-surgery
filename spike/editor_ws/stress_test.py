"""Robustness check on harder drawn variants: stronger slant/rotation, per-point wobble of the
strokes, random aspect squeeze. Still my own drawings, so only a rough proxy for real data."""
import numpy as np
import numpy_forward as nf
from tools import load_base, render, preprocess, transform
from persian_draw import DRAW
from edit import edit


def stress_sample(cls, n, seed, wobble=0.03, slant=(-0.3, 0.4), rot=15):
    r = np.random.RandomState(1000 + seed * 100 + cls)
    out = []
    for i in range(n):
        strokes, dots, _ = DRAW[cls](r, i)
        strokes = [[(x + r.normal(0, wobble), y + r.normal(0, wobble)) for x, y in pl] for pl in strokes]
        strokes = transform(strokes, slant=r.uniform(*slant), sx=r.uniform(0.65, 1.3),
                            sy=r.uniform(0.8, 1.1), rot=r.uniform(-rot, rot))
        pen = r.uniform(0.06, 0.18) if cls else r.uniform(0.05, 0.09)
        out.append(preprocess(render(strokes, pen, dots)))
    return np.array(out)


if __name__ == "__main__":
    w = edit(load_base())
    X = np.concatenate([stress_sample(c, 40, 5) for c in range(10)])
    Y = np.repeat(np.arange(10), 40)
    P = nf.forward(w, X, return_all=True)["persian_logits"].argmax(1)
    print("stress accuracy:", (P == Y).mean())
    C = np.zeros((10, 10), int)
    for t, p in zip(Y, P):
        C[t, p] += 1
    print(C)
    from tools import save_grid
    save_grid(X[::8], "viz_stress.png", ncol=10, scale=3)
