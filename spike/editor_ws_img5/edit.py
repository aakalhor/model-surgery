"""edit.py: hand-written Persian-digit head for the English-digit CNN.  Pure numpy, loads no images.

Every number below was typed by hand from the reasoning in NOTES.md.  Nothing here is fitted: no
least squares / regression / gradient steps / perceptron updates, and no mean activations used as weights.
Weights are small integers ("how strongly is this feature evidence for / against this digit").
"""
import numpy as np

# ----------------------------------------------------------------------------------------------
# Evidence table: Persian class -> {fc1 unit: integer weight}.  Units 0..127 are the original fc1
# units of the English network; 128+ are new units defined in NEW_UNITS below.
# What each unit "means" (from dissection on MNIST, the 50 photos and my own drawings) is in NOTES.md.
# ----------------------------------------------------------------------------------------------
HEAD = {
    # 0: thick ring / blob.  "Fat round mass" units up (86, 109, 77, 59, 57, 99).
    #    Down: thin-stroke unit 13, thin-loop units 8/25/113/15 (those are 5), stem+branch units 35/14.
    0: {86: 2, 109: 2, 77: 2, 59: 1, 57: 1, 99: 1,
        13: -2, 8: -2, 25: -2, 35: -2, 14: -1, 113: -1, 15: -1},
    # 1: one bare stroke.  English-"1" unit 68 and plain-stroke units up; anything that signals a
    #    second stroke / branch / loop down.
    1: {68: 4, 17: 2, 3: 1, 71: 1, 73: 1, 75: 1, 119: 1, 27: 1, 125: 1,
        35: -2, 102: -2, 94: -1, 84: -1, 28: -1, 53: -1, 44: -1, 0: -1, 60: -1, 20: -1},
    # 2: stem with ONE cup on the top right ("Y").  Up: stem+top-branch units (35, 102, 70, 14, 53) and the
    #    units that prefer 2 over 3/4 (12, 82, 50, 23, 5, 55).  Down: "wide / heavy top" units of 3 and 4
    #    (86, 48, 107, 58, 61, 28, 65), "/-stroke & left-cup" units of 6/9 (0, 60, 40, 25, 63, 85), bare-stroke
    #    units of 1 (68, 71, 3), V units (10, 21), lower-left-stem unit 128 (4).
    2: {12: 2, 82: 2, 50: 2, 35: 2, 23: 2, 55: 1, 14: 1, 70: 1, 102: 1, 53: 1, 5: 1, 114: 1,
        86: -2, 48: -2, 107: -2, 0: -2, 60: -2, 40: -2, 25: -2, 10: -2, 58: -2, 128: -2, 68: -4,
        85: -1, 28: -1, 71: -1, 3: -1, 65: -1, 63: -1, 21: -1, 61: -1, 16: -1},
    # 3: stem at left with a wide "w" on top.  Up: heavy/wide-top units (86, 109, 107, 110, 48) plus generic
    #    stem+branch units (94, 35, 102, 75).  Down: 4's units (16, 61, 58, 28, 65, 128), 2's units
    #    (12, 82, 23, 114, 50, 55), 1 (68), round blobs (20), 6/9 (60, 0), V (10), 76.
    3: {86: 2, 109: 2, 94: 2, 107: 1, 110: 1, 48: 1, 35: 1, 102: 1, 75: 1, 88: 1,
        23: -3, 16: -2, 61: -2, 58: -2, 114: -2, 12: -2, 82: -2, 68: -2, 20: -2, 128: -2,
        28: -1, 65: -1, 55: -1, 60: -1, 0: -1, 10: -1, 76: -1, 50: -1},
    # 4: stem at lower left with "<" arms pointing right.  Up: 16, 58, 61, 28, 65, 101, 72, 111, 23, 114 and the
    #    new lower-left-stem unit 128.  Down: 94/109/75/53 (stronger on 2,3), 12, loops/blobs (20, 32, 29),
    #    6/9 units (0, 60), 1 (68), V (10).
    4: {128: 3, 16: 2, 58: 2, 23: 2, 61: 1, 28: 1, 65: 1, 101: 1, 72: 1, 35: 1, 111: 1, 114: 1,
        94: -2, 68: -2, 20: -2, 32: -2, 109: -1, 12: -1, 75: -1, 53: -1, 0: -1, 60: -1, 10: -1, 29: -1},
    # 5: thin-stroked closed heart / triangle with wide flat bottom.  Up: thin-loop + flat-bottom units.
    #    Down: fat-blob units (0), unit 30 (on for everything except 5), stem/branch units.
    5: {22: 2, 113: 2, 15: 2, 29: 1, 20: 1, 104: 1, 76: 1, 8: 1, 25: 1,
        109: -2, 30: -2, 59: -1, 86: -1, 94: -1, 44: -1, 77: -1, 35: -1, 102: -1, 14: -1},
    # 6: "y"/"4"-like: small cup top-left, long "/" stroke (also the mirrored-7 variant).
    #    Up: 25, 40, 67, 60, 63, 53, 88, 105 (shared by both variants) and 44, 94, 35 (main variant).
    #    Down: closed-loop units of 9 (9, 59, 113, 97, 79, 55), V units (10, 21, 22), 2/3/4 units (101, 5, 50, 23, 47, 36).
    6: {25: 2, 40: 2, 67: 2, 60: 1, 63: 1, 53: 1, 88: 1, 105: 1, 44: 1, 94: 1, 35: 1,
        9: -3, 101: -2, 5: -2, 22: -2, 59: -2, 113: -2, 55: -2, 10: -2, 21: -2,
        86: -2, 97: -1, 79: -1, 47: -1, 50: -1, 23: -1, 36: -1, 107: -1, 110: -1},
    # 7: "V".  Up: V/two-diagonal units (10, 21), 3, 22, 46, and open-top units 94, 44, 35.
    #    Down: 88/75/12/115/116 (need a stem or loop, all ~0 on V), 16/111 (the Λ units), 76, 50, 23, 20.
    7: {10: 2, 21: 2, 3: 1, 22: 1, 46: 1, 94: 1, 44: 1, 35: 1,
        88: -3, 75: -2, 16: -2, 111: -2, 115: -2, 116: -2, 76: -1, 12: -1, 50: -1, 23: -1, 20: -1},
    # 8: "Λ".  Up: 111 (almost exclusive), 10, 16, 83, 124, 36, 32, 7.
    #    Down: 112 (on for everything but Λ), the V/open-top units 35/44/53/65, 95, 20, 86, 88, 75.
    8: {111: 2, 10: 2, 16: 2, 83: 1, 124: 1, 36: 1, 32: 1, 7: 1,
        112: -2, 35: -1, 44: -1, 95: -1, 20: -1, 86: -1, 53: -1, 65: -1, 88: -1, 75: -1},
    # 9: closed loop top-left, stem going down-right.  Up: loop-with-tail units (55, 115, 59, 9, 116, 113, 97, 79), 75, 12.
    #    Down: 70/3/46/28/35/44/94/40/14 (on for 6, 7, 2 but ~0 for 9), 20 (big round blobs), 50.
    9: {55: 2, 115: 2, 59: 2, 9: 2, 116: 1, 113: 1, 97: 1, 79: 1, 75: 1, 12: 1,
        70: -2, 28: -2, 3: -2, 20: -2, 50: -2, 46: -1, 35: -1, 44: -1, 94: -1, 40: -1, 14: -1},
}
# Small offsets for 1 and 3: their rows have fewer strong positive features, so their own-class scores
# run ~15-20 lower than the other classes; +3 partly compensates (kept small so thick 2s do not turn into 3s).
BIAS = {0: 0.0, 1: 3.0, 2: 0.0, 3: 3.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0}


def ink_unit(cells, bias, gain):
    """A new fc1 row reading the 'ink occupancy' map = sum of ALL 32 pool2 channels at a 5x5 cell
    (about 1 where the image around the cell is blank, 25-30 where a stroke passes through it).
    cells: {(row, col): coefficient}.  Output = relu(gain * (sum coef * INK[row, col] + bias))."""
    t = np.zeros((32, 5, 5), np.float32)
    for (r, c), v in cells.items():
        t[:, r, c] = v * gain
    return t.reshape(-1), np.float32(bias * gain)


# New fc1 units, appended after the 128 original ones (the English head gets zero weight for them).
NEW_UNITS = [
    # unit 128: "the stem hangs at the lower LEFT and the lower right is empty".  That is the layout of the
    # Persian 4: its arms stick out to the right, so after centre-of-mass centring the stem sits in column 1,
    # while the stems of 2, 3, 6, 9 end in the lower middle / right.  A stroke cell has INK ~15-30; threshold 12.
    ink_unit({(4, 1): 1.0, (3, 1): 1.0, (4, 3): -1.0, (4, 4): -0.5}, bias=-12.0, gain=0.25),
]


def edit(weights):
    w = {k: np.array(v, copy=True) for k, v in weights.items()}
    rows = np.stack([u[0] for u in NEW_UNITS]).astype(np.float32)
    bs = np.array([u[1] for u in NEW_UNITS], np.float32)
    w["fc1.weight"] = np.concatenate([w["fc1.weight"], rows], 0)
    w["fc1.bias"] = np.concatenate([w["fc1.bias"], bs])
    w["fc2.weight"] = np.concatenate([w["fc2.weight"], np.zeros((10, len(NEW_UNITS)), np.float32)], 1)
    F = w["fc1.weight"].shape[0]
    P = np.zeros((10, F), np.float32)
    b = np.zeros(10, np.float32)
    for c, row in HEAD.items():
        for u, v in row.items():
            P[c, u] = v
        b[c] = BIAS[c]
    w["persian.W"] = P
    w["persian.b"] = b
    return w


if __name__ == "__main__":
    from numpy_forward import forward
    base = dict(np.load("base_weights.npz"))
    new = edit(base)
    m = np.load("mnist_sample.npz")
    a0 = (forward(base, m["x"] / 255.0).argmax(1) == m["y"]).mean()
    out = forward(new, m["x"] / 255.0, return_all=True)
    a1 = (out["english_logits"].argmax(1) == m["y"]).mean()
    print("English acc on mnist_sample: base %.4f  edited %.4f" % (a0, a1))
    print("persian_logits shape:", out["persian_logits"].shape, " fc1 width:", new["fc1.weight"].shape[0])
