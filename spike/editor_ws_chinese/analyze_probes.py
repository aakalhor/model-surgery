"""Dissect conv2 channels (after pool2, 32ch x 5x5) with drawn stroke probes."""
import numpy as np
from PIL import Image, ImageDraw
from numpy_forward import forward
W = dict(np.load("base_weights.npz"))
print({k: v.shape for k, v in W.items()})

def line(p0, p1, width=2):
    im = Image.new("L", (28, 28), 0)
    ImageDraw.Draw(im).line([p0, p1], fill=255, width=width)
    return np.asarray(im, dtype=np.float32) / 255.0

probes = {
 "H_full": line((4, 14), (23, 14)),
 "V_full": line((14, 4), (14, 23)),
 "D/ ": line((6, 22), (22, 6)),
 "D\\ ": line((6, 6), (22, 22)),
 "H_end_left": line((14, 14), (27, 14)),   # stroke starting at centre going right (left end visible)
 "H_end_right": line((0, 14), (14, 14)),
 "V_end_top": line((14, 14), (14, 27)),
 "V_end_bot": line((14, 0), (14, 14)),
 "blank": np.zeros((28, 28), np.float32),
}
names = list(probes)
X = np.stack([probes[n] for n in names])
out = forward(W, X, return_all=True)
p2 = out["pool2"]  # N,32,5,5
np.set_printoptions(precision=1, suppress=True, linewidth=220)
print("per-channel max over space, per probe:", names)
for c in range(32):
    print(c, " ".join(f"{p2[i, c].max():6.2f}" for i in range(len(names))), " | sum", " ".join(f"{p2[i, c].sum():6.1f}" for i in range(4)))
