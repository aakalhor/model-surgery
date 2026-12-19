"""Synthetic Persian digits drawn from the text descriptions in persian_digits.md.
Used only to LOOK at shapes and to probe/check unit responses; never used as weights.
Each class has a few stroke-level variants; random slant/aspect/pen width jitter is added."""
import numpy as np
from tools import render, preprocess, arc, bez, transform


def d0(r, v):
    # small dot / blob / tiny ring / small diamond. Drawn tiny with a normal pen -> after the
    # 20px rescale it becomes a fat blob or thick ring.
    k = v % 4
    a = r.uniform(0.8, 1.3)
    if k == 0:   # filled dot
        return [], [(0.5, 0.5, 0.05 * a)], {"dots_only": True}
    if k == 1:   # tiny hollow circle
        return [arc(0.5, 0.5, 0.05 * a, 0.05, 0, 360)], [], {}
    if k == 2:   # small diamond
        s = 0.05
        return [[(0.5, 0.5 - s * a), (0.5 + s, 0.5), (0.5, 0.5 + s * a), (0.5 - s, 0.5), (0.5, 0.5 - s * a)]], [], {}
    # short thick dab
    return [[(0.48, 0.47), (0.52, 0.53 * a / a)]], [], {}


def d1(r, v):
    k = v % 3
    if k == 0:
        return [[(0.5, 0.05), (0.5, 0.95)]], [], {}
    if k == 1:   # tiny flick at the top
        return [[(0.42, 0.1), (0.5, 0.05), (0.5, 0.95)]], [], {}
    return [bez((0.52, 0.05), (0.46, 0.5), (0.5, 0.95))], [], {}


def d2(r, v):
    k = v % 3
    tip = (0.78 + r.uniform(-0.05, 0.05), 0.05 + r.uniform(0, 0.05))
    if k == 0:   # stem + upward cup at top right
        return [bez(tip, (0.58, 0.32), (0.38, 0.12)), [(0.38, 0.12), (0.4, 0.95)]], [], {}
    if k == 1:   # rounder cup
        cup = arc(0.56, 0.08, 0.2, 0.18, 180, 0)[::-1]  # from right tip down and back up-left
        cup = arc(0.57, 0.1, 0.19, 0.17, 0, 180)        # lower half: right -> bottom -> left
        return [cup + [(0.38, 0.12), (0.4, 0.95)]], [], {}
    # angular tooth
    return [[tip, (0.6, 0.28), (0.4, 0.12), (0.42, 0.95)]], [], {}


def d3(r, v):
    k = v % 2
    if k == 0:
        top = bez((0.28, 0.12), (0.36, 0.32), (0.5, 0.1)) + bez((0.5, 0.1), (0.62, 0.32), (0.82, 0.06))
    else:
        top = [(0.28, 0.12), (0.39, 0.27), (0.5, 0.1), (0.62, 0.27), (0.8, 0.05)]
    return [top[::-1] + [(0.28, 0.12), (0.3, 0.95)]], [], {}


def d4(r, v):
    k = v % 3
    if k == 0:   # two leftward bumps (backwards-3 top) then tail
        s = bez((0.62, 0.06), (0.2, 0.06), (0.5, 0.22)) + bez((0.5, 0.22), (0.15, 0.36), (0.6, 0.45))
        return [s + [(0.6, 0.45), (0.55, 0.95)]], [], {}
    if k == 1:   # zigzag top with long tail
        return [[(0.65, 0.05), (0.35, 0.15), (0.6, 0.25), (0.35, 0.38), (0.6, 0.45), (0.55, 0.95)]], [], {}
    # Arabic-style backwards 3 with open lower curve
    s = bez((0.65, 0.08), (0.2, 0.05), (0.5, 0.3)) + bez((0.5, 0.3), (0.1, 0.45), (0.45, 0.95))
    return [s], [], {}


def d5(r, v):
    k = v % 2
    if k == 0:   # teardrop: round bottom, point at top
        left = bez((0.5, 0.08), (0.12, 0.55), (0.25, 0.8))
        bottom = arc(0.5, 0.72, 0.27, 0.2, 155, 25)[::-1]
        bottom = arc(0.5, 0.7, 0.28, 0.22, 160, 20, 20)
        right = bez((0.75, 0.8), (0.88, 0.55), (0.5, 0.08))
        loop = bez((0.5, 0.08), (0.05, 0.7), (0.5, 0.92)) + bez((0.5, 0.92), (0.95, 0.7), (0.5, 0.08))
        return [loop], [], {}
    # upside-down heart: small dent at top
    loop = bez((0.5, 0.18), (0.25, 0.0), (0.12, 0.45)) + bez((0.12, 0.45), (0.2, 0.9), (0.5, 0.92)) + \
        bez((0.5, 0.92), (0.8, 0.9), (0.88, 0.45)) + bez((0.88, 0.45), (0.75, 0.0), (0.5, 0.18))
    return [loop], [], {}


def d6(r, v):
    k = v % 2
    if k == 0:   # curled arm at top-left hanging, stem on the right
        s = bez((0.2, 0.32), (0.22, 0.05), (0.62, 0.08)) + bez((0.62, 0.08), (0.66, 0.5), (0.55, 0.95))
        return [s], [], {}
    # mirrored-7: straight top bar leftward, stem down
    return [[(0.22, 0.2), (0.3, 0.08), (0.65, 0.06), (0.6, 0.6), (0.52, 0.95)]], [], {}


def d7(r, v):
    k = v % 2
    if k == 0:
        return [[(0.15, 0.05), (0.5, 0.95), (0.85, 0.05)]], [], {}
    return [bez((0.15, 0.05), (0.45, 0.9), (0.5, 0.95)) + bez((0.5, 0.95), (0.55, 0.9), (0.85, 0.05))], [], {}


def d8(r, v):
    k = v % 2
    if k == 0:
        return [[(0.15, 0.95), (0.5, 0.05), (0.85, 0.95)]], [], {}
    return [bez((0.15, 0.95), (0.45, 0.1), (0.5, 0.05)) + bez((0.5, 0.05), (0.55, 0.1), (0.85, 0.95))], [], {}


def d9(r, v):
    k = v % 2
    if k == 0:
        loop = arc(0.48, 0.28, 0.18, 0.2, 0, 360, 30)
        return [loop, [(0.66, 0.28), (0.62, 0.95)]], [], {}
    loop = arc(0.48, 0.28, 0.18, 0.18, 20, 340, 30)  # nearly closed
    return [loop + [(0.66, 0.25), (0.62, 0.95)]], [], {}


DRAW = [d0, d1, d2, d3, d4, d5, d6, d7, d8, d9]


def sample(cls, n, seed=0, jitter=True, pen_range=(0.07, 0.16)):
    r = np.random.RandomState(seed * 100 + cls)
    out = []
    for i in range(n):
        strokes, dots, info = DRAW[cls](r, i)
        if jitter:
            strokes = transform(strokes, slant=r.uniform(-0.15, 0.25), sx=r.uniform(0.8, 1.15),
                                rot=r.uniform(-8, 8))
        pen = r.uniform(*pen_range)
        if cls == 0:
            pen = r.uniform(0.05, 0.08)
        big = render(strokes, pen, dots)
        out.append(preprocess(big))
    return np.array(out)


def dataset(n_per=20, seed=0, pen_range=(0.07, 0.16)):
    X = np.concatenate([sample(c, n_per, seed, pen_range=pen_range) for c in range(10)])
    Y = np.repeat(np.arange(10), n_per)
    return X, Y


if __name__ == "__main__":
    from tools import save_grid
    X, Y = dataset(10, seed=1)
    save_grid(X, "viz_persian_drawn.png", ncol=10, scale=4)
    print("saved viz_persian_drawn.png", X.shape)
