# analysis 8: conv1 filters, and pool1 channel responses to solid ink, blank, and edges of each polarity
import numpy as np
from numpy_forward import forward
np.set_printoptions(linewidth=250, precision=2, suppress=True)
W = dict(np.load("base_weights.npz"))
k = W["conv1.weight"][:, 0]; b = W["conv1.bias"]
img = np.zeros((6, 28, 28), np.float32)
img[0] = 1                       # solid ink
img[2, :, 14:] = 1               # ink right of a vertical edge
img[3, 14:, :] = 1               # ink below a horizontal edge
img[4, :, 13:15] = 1             # vertical 2px line
img[5, 13:15, :] = 1             # horizontal 2px line
p1 = forward(W, img, return_all=True)["pool1"]
for c in range(16):
    print("ch%2d bias %5.2f sum %5.2f | solid %4.2f blank %4.2f | Vedge L/R cols %s | Hedge rows %s | vline %4.2f hline %4.2f" % (
        c, b[c], k[c].sum(), p1[0, c, 6, 6], p1[1, c, 6, 6], p1[2, c, 6, 5:8], p1[3, c, 5:8, 6], p1[4, c, 6, 5:8].max(), p1[5, c, 5:8, 6].max()))
    print(k[c])
