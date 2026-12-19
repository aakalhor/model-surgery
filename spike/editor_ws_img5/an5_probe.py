# analysis 5: dissect pool2 channels with stroke probes (oriented long lines, filled area, blank) drawn by hand
import numpy as np
from PIL import Image, ImageDraw
from numpy_forward import forward
np.set_printoptions(linewidth=250, precision=1, suppress=True)
W = dict(np.load("base_weights.npz"))
def line(ang, w=3, off=(0, 0)):
    img = Image.new("L", (112, 112), 0); d = ImageDraw.Draw(img)
    c = np.array([56 + off[0]*4, 56 + off[1]*4]); v = np.array([np.cos(np.radians(ang)), -np.sin(np.radians(ang))]) * 200
    d.line([tuple(c - v), tuple(c + v)], fill=255, width=w*4)
    return np.asarray(img.resize((28, 28), Image.BILINEAR), np.float32) / 255
names = ["horiz -", "diag /", "vert |", "diag \\"]
res = []
for a in [0, 45, 90, 135]:
    acc = []
    for w in [2, 3]:
        for off in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)]:
            p2 = forward(W, line(a, w, off)[None], return_all=True)["pool2"][0]
            acc.append(p2[:, 1:4, 1:4].max(axis=(1, 2)))
    res.append(np.mean(acc, 0))
full = forward(W, np.ones((1, 28, 28), np.float32), return_all=True)["pool2"][0].mean(axis=(1, 2))
blank = forward(W, np.zeros((1, 28, 28), np.float32), return_all=True)["pool2"][0].mean(axis=(1, 2))
res = np.array(res)
print("ch   horiz  diag/  vert  diag\\   full  blank")
for c in range(32):
    print("%2d  " % c, " ".join("%5.1f" % v for v in res[:, c]), " %5.1f %5.1f" % (full[c], blank[c]))
print("conv2 bias", W["conv2.bias"])
