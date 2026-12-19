"""Row profiles (sum over columns) of individual H-type channels: probes at known y, then examples of 1,2,3,5."""
import numpy as np
from PIL import Image, ImageDraw
from lib_analysis import *
W, X, Y = load()
np.set_printoptions(precision=1, suppress=True, linewidth=250)
def bar(y, w):
    im = Image.new("L", (28, 28), 0); ImageDraw.Draw(im).rectangle([4, y, 23, y + w - 1], fill=255)
    return np.asarray(im, np.float32) / 255
chs = [14, 19, 5, 30, 2, 22, 21, 28]
for w in (2, 4):
    print(f"--- bar thickness {w}: rows = bar top y; per channel the 5 row sums")
    for y in range(3, 23, 2):
        p2 = forward(W, bar(y, w)[None], return_all=True)["pool2"][0]
        print(f"y={y:2d} " + " | ".join(f"ch{c}:" + " ".join(f"{v:3.0f}" for v in p2[c].sum(1)) for c in chs[:5]))
p2 = forward(W, X, return_all=True)["pool2"]
for cl in (1, 2, 3, 5):
    print(f"--- class {cl} examples: row sums")
    for i in np.where(Y == cl)[0]:
        ys = np.where(X[i].sum(1) > 2.0)[0]
        print(f"  inkrows {ys.min():2d}-{ys.max():2d} " + " | ".join(f"ch{c}:" + " ".join(f"{v:3.0f}" for v in p2[i, c].sum(1)) for c in chs[:5]))
