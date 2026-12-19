"""Region sums (3x3 coarse regions: Top/Mid/Bottom x Left/Centre/Right) of each hand-built
channel, averaged per drawn Persian class and per MNIST class. Used to choose thresholds of the
concept units by reasoning (what a clear stroke produces), not to fit weights."""
import numpy as np
import numpy_forward as nf
from tools import load_base, load_mnist
from persian_draw import dataset
from edit import add_feature_units, CH

RR = {"T": [0, 1], "M": [2], "B": [3, 4]}
CC = {"L": [0, 1], "C": [2], "R": [3, 4]}


def regions(m):  # m: (N,5,5)
    out = {}
    for rn, rr in RR.items():
        for cn, cc in CC.items():
            out[rn + cn] = m[:, rr][:, :, cc].sum((1, 2))
    return out


if __name__ == "__main__":
    base = load_base()
    w, H, _ = add_feature_units(base)
    X, Y = dataset(40, seed=3)
    f = nf.forward(w, X, return_all=True)["fc1"][:, H:H + len(CH) * 25].reshape(-1, len(CH), 5, 5)
    for j, ch in enumerate(CH):
        print("==", ch, " (rows: persian class; cols: TL TC TR ML MC MR BL BC BR)")
        for c in range(10):
            r = regions(f[Y == c, j])
            print(c, " ".join(f"{r[k].mean():5.2f}" for k in ["TL", "TC", "TR", "ML", "MC", "MR", "BL", "BC", "BR"]))
