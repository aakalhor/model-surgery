"""edit.py: hand-written Devanagari head for the English-digit CNN.  Pure numpy, loads no images.
Every number below was chosen by hand from the analysis described in NOTES.md."""
import numpy as np

# ---------------------------------------------------------------------------------------------
# Part 1.  Reuse of the English head.  Row c of ENG says how much each English class direction
# (a row of fc2) counts as evidence for Devanagari class c.  Reason: several Devanagari digits
# are, to this network, plain English digits (0=0, 1=9, 2=2, 7=6, closed-loop 4=8).
# ---------------------------------------------------------------------------------------------
ENG = {
    0: {0: 0.5},            # circle = English 0
    1: {9: 0.5},            # loop + tail = English 9
    2: {2: 1.0},            # English 2 (literally the same shape, so lean on it hardest)
    3: {2: 0.15, 3: 0.2, 5: 0.15},   # 2/3-like with a middle cusp
    4: {8: 0.4},            # two stacked lobes = English 8
    5: {4: 0.5},            # open cup at the top like an English 4
    6: {5: 0.2, 6: 0.1},    # left-hugging curves opening right, like 5/6
    7: {6: 0.5},            # English 6
    8: {4: -0.2},           # flat top bar: the opposite of an open-topped 4
    9: {3: 0.2, 8: 0.15, 5: 0.1},
}

# ---------------------------------------------------------------------------------------------
# Part 2.  Individual fc1 units.  PLUS[c]: units that fired on every example of digit c and stay
# low on the digits it is confused with.  MINUS[c]: units silent on digit c but active on its
# look-alikes.  Each listed unit gets +1 / -1 (a unit listed twice gets +2 / -2).
# The per-unit evidence (activation ranges on the examples, English selectivity) is in NOTES.md.
# ---------------------------------------------------------------------------------------------
PLUS = {
    0: [20, 36, 77, 57, 27, 24],
    1: [0, 58, 85, 94, 67, 48, 53],
    2: [9, 19, 63, 2, 96, 32],
    3: [105, 65, 12, 16, 79, 81, 126, 2],
    4: [14, 35, 102, 82, 114, 23, 86, 50],
    5: [83, 21, 28, 29],   # (13, 23, 82, 84 also fire on every 5 but equally on 2 and 3, so they carry no evidence)
    6: [36, 28, 22, 29, 86, 126, 60, 60, 47],   # 60 listed twice = weight +2
    7: [73, 121, 22, 28, 46, 101, 87, 61],
    8: [24, 47, 27, 80, 5, 110, 109, 78, 96],
    9: [88, 116, 95, 59, 87, 112, 11, 55],
}
MINUS = {
    0: [5, 13, 28, 73, 101, 23, 84, 126],
    1: [5, 23, 28, 82, 114, 76],
    2: [65, 105, 50, 24, 27, 35, 14, 22, 46],
    3: [24, 20, 27, 30, 14, 35, 102, 88],
    4: [113, 79, 9, 57, 85, 2, 19, 24, 105, 81],
    5: [59, 57, 79, 81, 109, 9, 96, 14, 102, 116],
    6: [82, 2, 19, 12, 83, 20, 24, 27, 77, 9, 63, 80],
    7: [13, 84, 9, 63, 88, 19, 82, 11, 24, 27, 80, 110],
    8: [20, 60, 60, 84, 126, 61, 65, 8, 40, 28],   # 60 listed twice = weight -2
    9: [20, 24, 27, 83, 25, 29, 85, 67, 14, 35, 36, 47],
}
BIAS = [0.0]*10

# ---------------------------------------------------------------------------------------------
# Part 3.  New fc1 units, written as spatial templates over pool2 (32 channels x 5 rows x 5 cols).
# Channel roles found by drawing stroke probes (an2.py): ch14 and ch19 fire on horizontal strokes
# (one pool row below the stroke) and are silent on vertical ones; ch0 and ch11 fire on vertical
# strokes and are silent on horizontal ones.
# Each template is a list of (channels, rows, cols, weight); the unit is ReLU(sum + bias).
# ---------------------------------------------------------------------------------------------
H_CH, V_CH = (14, 19), (0, 11)
ALL = (0, 1, 2, 3, 4)
NEW_UNITS = {
    # "open cup at the top": vertical prongs in the top two rows, a horizontal cup floor at mid
    # height, and NO horizontal stroke closing the top.  Devanagari 5 has it; 2/3/8/0/1 have a
    # horizontal arc or bar at the top instead.
    "cup": dict(bias=-3.0, parts=[(V_CH, (0, 1), ALL, 0.5), (H_CH, (2,), (0, 1, 2, 3), 0.5),
                                  (H_CH, (0, 1), ALL, -1.0)]),
}
# weight of each new unit for each Devanagari class
NEW_HEAD = {
    "cup": {5: 2.5, 2: -2.0, 3: -1.0, 8: -1.0},
}


def edit(weights):
    w = {k: np.array(v, dtype=np.float32) for k, v in weights.items()}
    F = w["fc1.weight"].shape[0]
    W = np.zeros((10, F), np.float32)
    for c in range(10):
        for e, a in ENG[c].items():
            W[c] += a * w["fc2.weight"][e]
        for u in PLUS[c]:
            W[c, u] += 1.0
        for u in MINUS[c]:
            W[c, u] -= 1.0
    # ---- append the new fc1 units; the English head gets zero weight for them ----
    names = list(NEW_UNITS)
    rows = np.zeros((len(names), 800), np.float32)
    bias = np.zeros(len(names), np.float32)
    for k, n in enumerate(names):
        t = np.zeros((32, 5, 5), np.float32)
        for chs, rs, cs, wt in NEW_UNITS[n]["parts"]:
            for ch in chs:
                for r in rs:
                    for col in cs:
                        t[ch, r, col] += wt
        rows[k] = t.reshape(-1)
        bias[k] = NEW_UNITS[n]["bias"]
    w["fc1.weight"] = np.concatenate([w["fc1.weight"], rows], 0)
    w["fc1.bias"] = np.concatenate([w["fc1.bias"], bias], 0)
    w["fc2.weight"] = np.concatenate([w["fc2.weight"], np.zeros((10, len(names)), np.float32)], 1)
    Wn = np.zeros((10, len(names)), np.float32)
    for k, n in enumerate(names):
        for c, a in NEW_HEAD[n].items():
            Wn[c, k] = a
    W = np.concatenate([W, Wn], 1)
    w["new.W"] = W
    w["new.b"] = np.array(BIAS, np.float32)
    return w


if __name__ == "__main__":
    # No images are loaded here.  Run check.py for the accuracy checks.
    new = edit(dict(np.load("base_weights.npz")))
    for k, v in new.items():
        print(k, v.shape)
    np.savez("edited_weights.npz", **new)
