"""Analysis toolkit: MNIST-style preprocessing, stroke drawing, Persian digit sketches from the
text descriptions in persian_digits.md, and helpers. Drawing/analysis only (no fitting)."""
import numpy as np
from PIL import Image, ImageDraw
import numpy_forward as nf

S = 200  # drawing canvas size (large, then downsampled)


def load_base():
    return {k: v for k, v in np.load("base_weights.npz").items()}


def load_mnist():
    d = np.load("mnist_sample.npz")
    return d["x"].astype(np.float32) / 255.0, d["y"]


def preprocess(big):
    """big: float array (H,W) in [0,1], white ink on black. MNIST-style: bbox -> longer side 20,
    keep aspect, paste in 28x28, shift centre of mass to centre."""
    ys, xs = np.nonzero(big > 0.05)
    if len(ys) == 0:
        return np.zeros((28, 28), np.float32)
    crop = big[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    sc = 20.0 / max(h, w)
    nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
    im = Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)
    small = np.asarray(im).astype(np.float32) / 255.0
    small = np.clip(small, 0, 1)
    canvas = np.zeros((28, 28), np.float32)
    oy, ox = (28 - nh) // 2, (28 - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    # centre of mass shift (integer)
    m = canvas.sum()
    cy = (canvas.sum(1) * np.arange(28)).sum() / m
    cx = (canvas.sum(0) * np.arange(28)).sum() / m
    dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
    canvas = np.roll(np.roll(canvas, dy, 0), dx, 1)
    return canvas


def render(strokes, width, dots=()):
    """strokes: list of polylines, each a list of (x,y) in unit coords [0,1] (y down).
    width: pen width in unit coords. dots: list of (x,y,r) filled discs."""
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    pw = max(1, int(round(width * S * 0.5)))
    for pl in strokes:
        pts = [(x * S * 0.5 + S * 0.25, y * S * 0.5 + S * 0.25) for x, y in pl]
        d.line(pts, fill=255, width=pw, joint="curve")
        for p in pts:  # round caps/joints
            d.ellipse([p[0] - pw / 2, p[1] - pw / 2, p[0] + pw / 2, p[1] + pw / 2], fill=255)
    for x, y, r in dots:
        cx, cy, rr = x * S * 0.5 + S * 0.25, y * S * 0.5 + S * 0.25, r * S * 0.5
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=255)
    return np.asarray(im).astype(np.float32) / 255.0


def arc(cx, cy, rx, ry, a0, a1, n=24):
    """points on an ellipse arc, angles in degrees (0 = right, 90 = down since y down)."""
    t = np.radians(np.linspace(a0, a1, n))
    return list(zip(cx + rx * np.cos(t), cy + ry * np.sin(t)))


def bez(p0, p1, p2, n=20):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.array, (p0, p1, p2))
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    return [tuple(p) for p in pts]


def transform(strokes, slant=0.0, sx=1.0, sy=1.0, rot=0.0):
    """slant: x += slant*(0.5-y) (positive leans right). rot in degrees."""
    out = []
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    for pl in strokes:
        q = []
        for x, y in pl:
            x = 0.5 + (x - 0.5) * sx + slant * (0.5 - y)
            y = 0.5 + (y - 0.5) * sy
            xr = 0.5 + c * (x - 0.5) - s * (y - 0.5)
            yr = 0.5 + s * (x - 0.5) + c * (y - 0.5)
            q.append((xr, yr))
        out.append(q)
    return out


def save_grid(imgs, path, ncol=10, scale=3, labels=None):
    imgs = np.asarray(imgs)
    n = len(imgs)
    nrow = (n + ncol - 1) // ncol
    G = np.zeros((nrow * 30, ncol * 30), np.float32) + 0.25
    for i, im in enumerate(imgs):
        r, c = divmod(i, ncol)
        G[r * 30 + 1:r * 30 + 29, c * 30 + 1:c * 30 + 29] = im
    Image.fromarray((G * 255).astype(np.uint8)).resize(
        (G.shape[1] * scale, G.shape[0] * scale), Image.NEAREST).save(path)


def fwd(weights, imgs):
    return nf.forward(weights, np.asarray(imgs, np.float32), return_all=True)
