# analysis 3: bigger contact sheet of chosen rows (for looking at details)
import numpy as np, sys
from PIL import Image
pe = np.load("persian_examples.npz"); x, y = pe["x"], pe["y"]
rows = [int(a) for a in sys.argv[1].split(",")]; s = 8
canvas = np.zeros((len(rows)*(28*s+4), 5*(28*s+4)), np.uint8) + 90
for r, d in enumerate(rows):
    for c, i in enumerate(np.where(y == d)[0]):
        im = np.kron(x[i], np.ones((s, s), np.uint8))
        canvas[r*(28*s+4)+2:r*(28*s+4)+2+28*s, c*(28*s+4)+2:c*(28*s+4)+2+28*s] = im
Image.fromarray(canvas).save("examples/big_%s.png" % sys.argv[1].replace(",", "_"))
