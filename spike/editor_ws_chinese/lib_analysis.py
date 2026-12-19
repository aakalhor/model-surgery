"""Shared helpers for analysis scripts (NOT used by edit.py)."""
import numpy as np
from PIL import Image, ImageFilter
from numpy_forward import forward

def load():
    W = dict(np.load("base_weights.npz"))
    d = np.load("examples.npz")
    return W, d["x"].astype(np.float32) / 255.0, d["y"]

def preprocess(img):
    """img float (h,w) in [0,1] -> MNIST-style 28x28 (bbox -> 20px longer side -> centre of mass)."""
    a = np.asarray(img, np.float32)
    ys, xs = np.where(a > 0.08)
    if len(ys) == 0:
        return np.zeros((28, 28), np.float32)
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((nw, nh), Image.BILINEAR)
    a = np.asarray(im, np.float32) / 255.0
    big = np.zeros((56, 56), np.float32)
    big[18:18 + nh, 18:18 + nw] = a
    yy, xx = np.mgrid[0:56, 0:56]
    m = big.sum()
    cy, cx = (yy * big).sum() / m, (xx * big).sum() / m
    oy, ox = int(round(cy - 13.5)), int(round(cx - 13.5))
    return big[oy:oy + 28, ox:ox + 28].copy()

def augment(x, rng):
    """Random writer-like distortion of one 28x28 example, then re-preprocess."""
    im = Image.fromarray((x * 255).astype(np.uint8)).resize((112, 112), Image.BILINEAR)
    ang = rng.uniform(-10, 10)
    sx, sy = rng.uniform(0.75, 1.25), rng.uniform(0.75, 1.25)
    sh = rng.uniform(-0.2, 0.2)
    c = 56.0
    # affine: output->input mapping
    a, b = 1 / sx, sh
    d, e = 0.0, 1 / sy
    im = im.rotate(ang, resample=Image.BILINEAR)
    im = im.transform((112, 112), Image.AFFINE, (a, b, c - a * c - b * c, d, e, c - d * c - e * c), resample=Image.BILINEAR)
    t = rng.integers(0, 3)
    if t == 1:
        im = im.filter(ImageFilter.MaxFilter(5))
    elif t == 2:
        im = im.filter(ImageFilter.MinFilter(3))
    arr = np.asarray(im, np.float32) / 255.0
    if arr.max() < 0.3:
        arr = np.asarray(Image.fromarray((x * 255).astype(np.uint8)).resize((112, 112)), np.float32) / 255.0
    arr = np.asarray(Image.fromarray((arr * 255).astype(np.uint8)).resize((40, 40), Image.BILINEAR), np.float32) / 255.0
    arr = arr * rng.uniform(0.7, 1.0)
    return preprocess(arr)

def aug_set(X, Y, n=20, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for x, y in zip(X, Y):
        for _ in range(n):
            xs.append(augment(x, rng)); ys.append(y)
    return np.stack(xs), np.array(ys)

def confusion(pred, Y):
    C = np.zeros((10, 10), int)
    for p, y in zip(pred, Y):
        C[y, p] += 1
    return C
