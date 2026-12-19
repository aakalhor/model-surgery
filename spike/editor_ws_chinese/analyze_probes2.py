"""Orientation selectivity of pool2 channels vs stroke width (sum over 5x5 map), plus slightly tilted bars."""
import numpy as np
from PIL import Image, ImageDraw
from numpy_forward import forward
W = dict(np.load("base_weights.npz"))
def line(p0, p1, width):
    im = Image.new("L", (28, 28), 0)
    ImageDraw.Draw(im).line([p0, p1], fill=255, width=width)
    return np.asarray(im, dtype=np.float32) / 255.0
kinds = {"H": ((4, 14), (23, 14)), "Hrise": ((4, 16), (23, 12)), "V": ((14, 4), (14, 23)), "/": ((6, 22), (22, 6)), "\\": ((6, 6), (22, 22)),
         "steep/": ((10, 23), (17, 4)), "steep\\": ((10, 4), (17, 23))}
res = {}
for k, (a, b) in kinds.items():
    X = np.stack([line(a, b, w) for w in (1, 2, 3, 4, 5)])
    X = np.concatenate([X, X * 0.5])  # also faint strokes
    res[k] = forward(W, X, return_all=True)["pool2"].sum((2, 3))  # 10,32
print("channel: for each kind, sums at widths 1..5 (full intensity)")
for c in range(32):
    print(f"{c:2d} " + " | ".join(k + " " + " ".join(f"{v:4.0f}" for v in res[k][:5, c]) for k in kinds))
print("faint (0.5 intensity) width 2,3:")
for c in range(32):
    print(f"{c:2d} " + " | ".join(k + " " + " ".join(f"{v:4.0f}" for v in res[k][6:8, c]) for k in kinds))
