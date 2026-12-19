# analysis 6: hand-defined orientation composites of pool2 channels; show 5x5 maps per Persian class
import numpy as np, sys
from numpy_forward import forward
from synth import make_set
np.set_printoptions(linewidth=250, precision=0, suppress=True)
W = dict(np.load("base_weights.npz"))
COMP = {"HOR": {14: 1, 19: 1, 22: 1}, "VERT": {11: 1, 0: 1, 3: 1, 25: 1},
        "SLASH": {13: 1, 20: 1, 23: 1, 24: 1, 17: 1, 14: -.5, 19: -.5}, "BACK": {7: 1, 31: 1, 18: 1, 29: 1, 14: -.5, 19: -.5, 11: -.5},
        "INK": {c: 1 for c in range(32)}}
def comp(p2, name):
    return sum(v * p2[:, c] for c, v in COMP[name].items())
if __name__ == "__main__":
    pe = np.load("persian_examples.npz")
    if "synth" in sys.argv: X, Y = make_set(40, 3)
    else: X, Y = pe["x"]/255.0, pe["y"]
    p2 = forward(W, X, return_all=True)["pool2"]
    for d in range(10):
        print("=== digit", d, "  (cols: HOR | VERT | SLASH | BACK | INK/4), class mean then min")
        M = [comp(p2[Y == d], n) for n in COMP]
        M[-1] = M[-1] / 4
        for stat in ("mean", "min"):
            for r in range(5):
                print("   " + "  |  ".join(" ".join("%3.0f" % v for v in (m.mean(0) if stat == "mean" else m.min(0))[r]) for m in M))
            print()
