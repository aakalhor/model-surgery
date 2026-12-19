"""Synthetic Persian digits drawn by hand-specified strokes (PIL), preprocessed MNIST-style.
Used ONLY as a sanity/validation set for hand-written rules (no weights are fitted to it).
Stroke geometry comes from persian_digits.md corrected by what the 50 photos show."""
import numpy as np
from PIL import Image, ImageDraw

S = 240  # drawing canvas


def _preprocess(img):
    a = np.asarray(img, np.float32)
    ys, xs = np.where(a > 30)
    if len(ys) == 0:
        return np.zeros((28, 28), np.float32)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    sc = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    a = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((nw, nh), Image.LANCZOS), np.float32)
    a = np.clip(a, 0, 255)
    c = np.zeros((28, 28), np.float32)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    c[y0:y0 + nh, x0:x0 + nw] = a
    m = c.sum()
    cy = (c.sum(1) * np.arange(28)).sum() / m
    cx = (c.sum(0) * np.arange(28)).sum() / m
    dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
    c = np.roll(np.roll(c, dy, 0), dx, 1)
    return c / 255.0


def _smooth(pts, n=12):
    """Chaikin-ish smoothing of a polyline to make it look hand drawn."""
    pts = np.asarray(pts, float)
    for _ in range(2):
        q = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(pts[-1])
        pts = np.array(q)
    return pts


def _draw(strokes, width, rng, smooth=True, fill_poly=None):
    img = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(img)
    ang = rng.uniform(-0.12, 0.12); sh = rng.uniform(-0.12, 0.12)
    ax = rng.uniform(0.8, 1.15)
    def T(p):
        p = np.asarray(p, float) - 0.5
        p = p * [ax, 1.0]
        p = p + np.stack([sh * p[:, 1], np.zeros(len(p))], 1)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        p = p @ R.T
        return (p * 0.55 + 0.5) * S
    if fill_poly is not None:
        d.polygon([tuple(q) for q in T(fill_poly)], fill=255)
    for st in strokes:
        st = np.asarray(st, float)
        st = st + rng.normal(0, 0.025, st.shape)
        if smooth:
            st = _smooth(st)
        p = T(st)
        w = int(width * S * 0.55)
        d.line([tuple(q) for q in p], fill=255, width=w, joint="curve")
        r = w / 2
        for q in p:
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)
    return _preprocess(img)


def draw_digit(d, rng):
    u = rng.uniform
    w = u(0.08, 0.2)
    if d == 0:
        n = 10; rx, ry = u(0.3, 0.5), u(0.3, 0.5)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rad = 1 + rng.normal(0, 0.08, n)
        poly = np.stack([0.5 + rx * rad * np.cos(t), 0.5 + ry * rad * np.sin(t)], 1)
        ring = np.vstack([poly, poly[:1]])
        ww = u(0.25, 0.6) * min(rx, ry) * 2   # thick: the dot is tiny in the original and gets blown up
        if u(0, 1) < 0.3:
            return _draw([ring], ww, rng, fill_poly=poly)
        return _draw([ring], ww, rng)
    if d == 1:
        s = u(-0.05, 0.22)
        return _draw([[(0.5 - s / 2, 0), (0.5 + u(-.03, .03), 0.5), (0.5 + s / 2, 1)]], w, rng)
    if d == 2:
        bx = u(0.4, 0.8)
        stem = [(0.25, 0.0), (0.33, 0.3), ((0.33 + bx) / 2 + u(-.04, .04), 0.65), (bx, 1.0)]
        cup = [(u(0.7, 0.95), u(0.0, 0.1)), (0.68, 0.25), (0.5, u(0.3, 0.42)), (0.33, 0.3)]
        return _draw([stem, cup], w, rng)
    if d == 3:
        bx = u(0.3, 0.6)
        stem = [(0.12, 0.05), (0.2, 0.3), ((0.2 + bx) / 2, 0.65), (bx, 1.0)]
        wv = [(u(0.85, 1.0), u(0.0, 0.1)), (0.78, 0.28), (0.62, 0.3), (0.55, u(0.03, 0.15)), (0.45, 0.3), (0.3, 0.35), (0.2, 0.3)]
        return _draw([stem, wv], w * 0.85, rng)
    if d == 4:
        if u(0, 1) < 0.12:  # Arabic-style variant
            st = [(0.6, 0.0), (0.3, 0.2), (0.6, 0.42), (0.25, 0.6), (0.35, 0.95), (0.85, 0.95)]
            return _draw([st], w, rng)
        bx = u(0.15, 0.4)
        stem = [(0.15, 0.3), (0.18, 0.6), (bx, 1.0)]
        up = [(0.15, 0.3), (0.3, 0.42), (0.5, 0.3), (u(0.75, 0.95), u(0.0, 0.15))]
        lo = [(0.45, 0.33), (0.6, 0.42), (u(0.8, 1.0), u(0.38, 0.5))]
        return _draw([stem, up, lo], w * 0.85, rng)
    if d == 5:
        dent = u(0.0, 0.18); top = u(-0.12, 0.05)
        st = [(0.5, top), (0.2, 0.5), (0.02, 0.85), (0.25, 0.95), (0.5, 0.92 - dent), (0.75, 0.95), (0.98, 0.85),
              (0.8, 0.5), (0.5 + u(-.1, .1), 0.05)]
        return _draw([st], w * 0.8, rng)
    if d == 6:
        if u(0, 1) < 0.15:  # mirrored-7 variant
            st = [(0.05, 0.1), (0.4, 0.05), (0.7, 0.1), (0.78, 0.5), (0.9, 1.0)]
            return _draw([st], w, rng)
        bx = u(0.25, 0.55)
        long = [(u(0.75, 0.95), 0.0), (0.65, 0.4), (bx, 1.0)]
        cup = [(u(0.1, 0.3), u(0.0, 0.12)), (0.15, 0.3), (0.3, 0.47), (0.65, 0.42)]
        return _draw([long, cup], w, rng)
    if d == 7:
        return _draw([[(u(0.0, 0.15), 0.0), (0.5 + u(-.1, .1), 1.0), (u(0.85, 1.0), 0.0)]], w, rng, smooth=False)
    if d == 8:
        return _draw([[(u(0.0, 0.15), 1.0), (0.5 + u(-.1, .1), 0.0), (u(0.85, 1.0), 1.0)]], w, rng, smooth=False)
    if d == 9:
        r = u(0.16, 0.26); cx, cy = 0.35, 0.25
        t = np.linspace(-0.2, 2 * np.pi - u(0.2, 0.9), 10)
        loop = np.stack([cx + r * np.cos(t), cy - r * np.sin(t)], 1)
        stem = [loop[0], (cx + r + 0.03, 0.45), (u(0.55, 0.88), 1.0)]
        return _draw([loop, stem], w * 0.85, rng)


def make_set(n_per=40, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for d in range(10):
        for _ in range(n_per):
            X.append(draw_digit(d, rng)); Y.append(d)
    return np.array(X, np.float32), np.array(Y)


if __name__ == "__main__":
    X, Y = make_set(8, 1)
    s = 4
    canvas = np.zeros((10 * (28 * s + 2), 8 * (28 * s + 2)), np.uint8) + 90
    for i in range(len(X)):
        r, c = Y[i], i % 8
        canvas[r * (28 * s + 2) + 1:r * (28 * s + 2) + 1 + 28 * s, c * (28 * s + 2) + 1:c * (28 * s + 2) + 1 + 28 * s] = \
            np.kron((X[i] * 255).astype(np.uint8), np.ones((s, s), np.uint8))
    Image.fromarray(canvas).save("synth_sheet.png")
