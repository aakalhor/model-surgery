import numpy as np
from PIL import Image
from lib_analysis import *
W, X, Y = load()
XA, YA = aug_set(X, Y, n=2, seed=1)
# check preprocess reproduces the originals roughly
P = np.stack([preprocess(x) for x in X])
print("preprocess idempotence mean abs diff:", np.abs(P - X).mean())
sheet = np.zeros((10 * 28, 10 * 28), np.float32)
for i in range(100):
    c, k = YA[i], i % 10
    sheet[c * 28:(c + 1) * 28, k * 28:(k + 1) * 28] = XA[i]
Image.fromarray((sheet * 255).astype(np.uint8)).resize((840, 840), Image.NEAREST).save("aug_sheet.png")
