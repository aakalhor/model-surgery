"""edit(weights) -> weights with a hand-written Persian-digit head.

Everything here is set by hand from reasoning about strokes (see NOTES.md). No weight is fitted
to any image. Pure numpy, deterministic.

Pipeline added to the network (English path untouched; old units get 0 weight from new ones,
fc2 gets 0 columns for the new fc1 units):
  conv1 +1 channel   INK (copies the pixel)
  conv2 +8 channels  INK / VERT / HORZ / DIAG/ / DIAG\\ / SOLID / CUP / PEAK, hand kernels that
                     read only the INK channel
  fc1  +200 units    one copy unit per (new channel, 5x5 pool2 cell): "feature X at cell (r,c)"
  fc1  +1 unit       BLOB: thresholded "large filled area" concept
  persian head       hand-written 5x5 templates per class over the copy units, the BLOB unit,
                     two existing fc1 units (17, 50) and a few English-logit terms (English logits
                     are linear in fc1, so these are hand-chosen combinations of existing units).
"""
import numpy as np

CH = ["INK", "VERT", "HORZ", "DIAG/", "DIAG\\", "SOLID", "CUP", "PEAK"]


# ----------------------------------------------------------------------------- new conv units
def conv2_kernels():
    K, b = {}, {}
    k = np.zeros((3, 3)); k[1, 1] = 1.0
    K["INK"], b["INK"] = k, 0.0
    k = np.array([[-0.5, 1, -0.5]] * 3, float)          # centre column on, side columns off
    K["VERT"], b["VERT"] = k, -0.5
    K["HORZ"], b["HORZ"] = k.T.copy(), -0.5
    k = np.full((3, 3), -0.25); k[0, 2] = k[1, 1] = k[2, 0] = 1.0; k[0, 0] = k[2, 2] = -1.0
    K["DIAG/"], b["DIAG/"] = k, -1.0                    # bottom-left -> top-right
    k = np.full((3, 3), -0.25); k[0, 0] = k[1, 1] = k[2, 2] = 1.0; k[0, 2] = k[2, 0] = -1.0
    K["DIAG\\"], b["DIAG\\"] = k, -1.0                  # top-left -> bottom-right
    K["SOLID"], b["SOLID"] = np.ones((3, 3)), -7.5      # all 9 pool1 cells inked = filled area
    # small U (cup opening upward): ink at the two upper corners and bottom centre, hollow middle
    K["CUP"], b["CUP"] = np.array([[1, -1, 1], [0.5, -1, 0.5], [0, 1, 0]], float), -2.5
    # small Lambda (tooth / peak pointing up): ink at top centre and lower corners, hollow below peak
    K["PEAK"], b["PEAK"] = np.array([[0, 1, 0], [0.5, -1, 0.5], [1, -1, 1]], float), -2.5
    return K, b


def add_feature_units(w):
    w = {k: np.asarray(v, np.float32).copy() for k, v in w.items()}
    c1w, c1b = w["conv1.weight"], w["conv1.bias"]
    ink = np.zeros((1, 1, 3, 3), np.float32); ink[0, 0, 1, 1] = 1.0
    w["conv1.weight"] = np.concatenate([c1w, ink], 0)
    w["conv1.bias"] = np.concatenate([c1b, [0.0]]).astype(np.float32)
    n1 = w["conv1.weight"].shape[0]
    c2w, c2b = w["conv2.weight"], w["conv2.bias"]
    O = c2w.shape[0]
    c2w = np.concatenate([c2w, np.zeros((O, 1, 3, 3), np.float32)], 1)  # old channels ignore INK
    K, B = conv2_kernels()
    new = np.zeros((len(CH), n1, 3, 3), np.float32)
    nb = np.zeros(len(CH), np.float32)
    for i, name in enumerate(CH):
        new[i, n1 - 1] = K[name]
        nb[i] = B[name]
    w["conv2.weight"] = np.concatenate([c2w, new], 0)
    w["conv2.bias"] = np.concatenate([c2b, nb]).astype(np.float32)
    f1w, f1b = w["fc1.weight"], w["fc1.bias"]
    H, nin_old = f1w.shape
    nnew = len(CH) * 25
    f1w = np.concatenate([f1w, np.zeros((H, nnew), np.float32)], 1)    # old fc1 ignore new maps
    rows = np.zeros((nnew, nin_old + nnew), np.float32)
    rows[np.arange(nnew), nin_old + np.arange(nnew)] = 1.0              # copy units
    w["fc1.weight"] = np.concatenate([f1w, rows], 0)
    w["fc1.bias"] = np.concatenate([f1b, np.zeros(nnew, np.float32)]).astype(np.float32)
    w["fc2.weight"] = np.concatenate([w["fc2.weight"], np.zeros((10, nnew), np.float32)], 1)
    return w, H, nin_old


def fi(H, ch, r, c):
    """fc1 index of the copy unit for channel ch at pool2 cell (r, c)."""
    return H + CH.index(ch) * 25 + r * 5 + c


# ----------------------------------------------------------------------------- templates
# 5x5 grids over the pool2 cells (row 0 = top of digit, col 0 = left). Symbols:
SYM = {"*": 2.0, "+": 1.0, "o": 0.5, ".": 0.0, "~": -0.5, "-": -1.0, "=": -2.0}


def grid(s):
    rows = [r.split() for r in s.strip().splitlines()]
    assert len(rows) == 5 and all(len(r) == 5 for r in rows), s
    return np.array([[SYM[t] for t in r] for r in rows])


ALL = lambda sym: grid("\n".join([" ".join([sym] * 5)] * 5))

TEMPL = {
    0: {  # filled blob / thick ring: handled by the BLOB concept unit below
    },
    1: {  # one vertical stroke in the middle column, nothing else
        "INK": grid("""
            - ~ + ~ -
            - ~ + ~ -
            - ~ + ~ -
            - ~ + ~ -
            - ~ + ~ -"""),
        "VERT": grid("""
            . . + . .
            . . + . .
            . . + . .
            . . + . .
            . . + . ."""),
        "HORZ": ALL("~"),
        "DIAG/": ALL("~"),
        "DIAG\\": ALL("~"),
    },
    2: {  # stem in the middle column reaching the top; ONE cup/tooth at the top-right
        "INK": grid("""
            . . + o +
            . . + + o
            - ~ + ~ -
            - ~ + - -
            - ~ + - -"""),
        "VERT": grid("""
            . . . . .
            . ~ + . .
            . ~ + . .
            . ~ + . .
            . ~ + . ."""),
        "DIAG/": grid("""
            . . . + +
            . . . + +
            . . . . .
            . . . . .
            . . . . ."""),
        "CUP": grid("""
            . . + + .
            . . + + .
            . . . . .
            . . . . .
            . . . . ."""),
        "DIAG\\": grid("""
            - - . . .
            - - . . .
            - - . . .
            . . . . .
            . . . . ."""),
    },
    3: {  # like 2 but the top band is wider (two teeth): ink across 4 columns at the top, and
          # the stem is pushed left (centre of mass pulled right by the wide top)
        "INK": grid("""
            . + o + +
            . + + + +
            - + o - -
            - + o - -
            - + o - -"""),
        "VERT": grid("""
            . . . . .
            . + ~ . .
            . + . . .
            . + o . .
            . + o . ."""),
        "HORZ": grid("""
            . . . . .
            . . + + +
            . . . . .
            . . . . .
            . . . . ."""),
        "CUP": grid("""
            . . * * *
            . . * * *
            . . . . .
            . . . . .
            . . . . ."""),
        "PEAK": grid("""
            . . * * .
            . . * * .
            . . . . .
            . . . . .
            . . . . ."""),
        "DIAG\\": grid("""
            - - . . .
            - - . . .
            - - . . .
            . . . . .
            . . . . ."""),
    },
    4: {  # zigzag (several non-vertical strokes stacked) at the top-left, no vertical stroke on
          # the right at the top, vertical tail only in the lower part, right of centre
        "INK": grid("""
            . + + o -
            . + o . -
            . + + . -
            - - + + -
            - - + + -"""),
        "HORZ": grid("""
            . + + . .
            . + + . .
            . + + . .
            . . . . .
            . . . . ."""),
        "VERT": grid("""
            . ~ - - -
            . ~ - - -
            . ~ - - .
            . . + + .
            . . + + ."""),
    },
    5: {  # closed loop over the whole height: pointed top in the middle, round bottom spanning
          # 3 columns, two vertical sides, empty middle, no solid fill
        "INK": grid("""
            - . + . -
            . + o + .
            . + - + .
            . + - + .
            - o + o -"""),
        "VERT": grid("""
            . . . . .
            . o . o .
            . o . o .
            . o . o .
            . . . . ."""),
        "HORZ": grid("""
            . . o . .
            . . . . .
            . . . . .
            . . + . .
            . + + + ."""),
        "SOLID": ALL("="),
        "CUP": ALL("-"),
    },
    6: {  # arm across the top to the left, curl hanging at left, stem on the RIGHT reaching the
          # top, nothing between curl and stem below the arm (open, unlike 9)
        "INK": grid("""
            . + + + .
            . + . + .
            - - - + .
            - - . + -
            - - + + -"""),
        "VERT": grid("""
            . . . . .
            . . . + .
            . . . + .
            . . . + .
            . . . . ."""),
        "HORZ": grid("""
            . + + . .
            . . . . .
            . - - . .
            . - - . .
            . . . . ."""),
    },
    7: {  # V: ink at the two top corners, point at bottom centre, nothing at bottom corners
        "INK": grid("""
            + + - + +
            o + - + o
            . o . o .
            - . + . -
            = - + - ="""),
        "DIAG\\": grid("""
            + + . . .
            + + . . .
            . + + . .
            . . + . .
            . . . . ."""),
        "DIAG/": grid("""
            . . . + +
            . . . + +
            . . + + .
            . . + . .
            . . . . ."""),
        "CUP": grid("""
            . . . . .
            . . . . .
            . * * * .
            . * * * .
            . * * * ."""),
    },
    8: {  # Lambda: point at top centre, ink at the two bottom corners, nothing at bottom centre
        "INK": grid("""
            = - + - =
            - . + . -
            . o . o .
            o + - + o
            + + - + +"""),
        "DIAG/": grid("""
            . . . . .
            . . + . .
            . . + + .
            + + . . .
            + + . . ."""),
        "DIAG\\": grid("""
            . . . . .
            . . + . .
            . + + . .
            . . . + +
            . . . + +"""),
        "PEAK": grid("""
            . * * * .
            . * * * .
            . * * * .
            . . . . .
            . . . . ."""),
    },
    9: {  # small loop at the top (left), stem from its right side down to the bottom
        "INK": grid("""
            . + + + -
            . + o + -
            . + + + -
            - - o o -
            - - o o -"""),
        "VERT": grid("""
            . o . o .
            . o . o .
            . . . . .
            . . o o .
            . . o o ."""),
    },
}

# hand-chosen English-head terms: (persian class, english class, weight).
# English 1 = a lone vertical stroke; English 9 = loop on top of a stem (also used AGAINST 4,
# which has no closed loop); -E1 against 4 because units 17/50 (used for 4) also fire on thick
# straight strokes; English 5 = open top part with bends (probe: drawn 4s score E5>E9); English 7 = top bar with a descending stroke (= Persian 6);
# English 0 = a closed ring (supports 5).
ENGLISH_TERMS = [(1, 1, 0.5), (9, 9, 0.5), (4, 9, -0.3), (4, 5, 0.3), (4, 1, -0.3), (5, 0, 0.5), (6, 7, 0.5)]

# hand-chosen existing fc1 units (persian class, fc1 unit, weight), from find_units_4v9.py:
#  u17 fires on a zigzag / backwards-3 drawn primitive (2.8 / 2.0) and on MNIST 3s, ~0 on a
#      closed loop on a stem (9-like) and ~0 on the 2/3 top hooks -> "stacked bends" unit.
#  u50 fires on zigzag / backwards-3 (2.6 / 2.3), exactly 0 on closed loops; also on MNIST 5/6/3
#      and on 2/3 hooks -> "open (non-loop) bent top" unit; used with a smaller weight.
UNIT_TERMS = [(4, 17, 1.5), (4, 50, 1.0)]

# per-class bias (hand-set; see NOTES). Persian 4's template is deliberately sparse (its zigzag is
# finer than the 5x5 grid), while the 9 template also collects the INK cells of the compact top
# part that 4 and 9 share; a small +1 offsets part of that shared evidence.
BIAS = np.zeros(10)
BIAS[4] = 1.0



# Thresholded concept units (new fc1 rows reading the new pool2 maps directly):
# (name, {channel: 5x5 weight grid}, bias, {persian class: head weight})
CONCEPTS = [
    # a real filled area: >4 cells' worth of SOLID. A thick pen stroke crossing itself gives at
    # most 1-3 such cells, a scaled-up dot/dab (Persian 0) gives 10-25.
    ("BLOB", {"SOLID": ALL("+")}, -4.0, {0: 3.0}),
]


def add_concepts(w, nin_old):
    rows, bs, heads = [], [], []
    nin = w["fc1.weight"].shape[1]
    for name, chans, bias, head in CONCEPTS:
        row = np.zeros(nin, np.float32)
        for ch, g in chans.items():
            j = CH.index(ch)
            row[nin_old + j * 25: nin_old + (j + 1) * 25] += g.reshape(-1)
        rows.append(row); bs.append(bias); heads.append(head)
    w["fc1.weight"] = np.concatenate([w["fc1.weight"], np.array(rows)], 0)
    w["fc1.bias"] = np.concatenate([w["fc1.bias"], np.array(bs, np.float32)])
    w["fc2.weight"] = np.concatenate([w["fc2.weight"], np.zeros((10, len(rows)), np.float32)], 1)
    return heads


def edit(weights):
    w, H, nin_old = add_feature_units(weights)
    F0 = w["fc1.weight"].shape[0]
    heads = add_concepts(w, nin_old)
    F = w["fc1.weight"].shape[0]
    PW = np.zeros((10, F), np.float32)
    for k, head in enumerate(heads):
        for c, a in head.items():
            PW[c, F0 + k] += a
    for c, chans in TEMPL.items():
        for ch, g in chans.items():
            for r in range(5):
                for col in range(5):
                    PW[c, fi(H, ch, r, col)] += g[r, col]
    pb = BIAS.astype(np.float32).copy()
    for pc, u, a in UNIT_TERMS:
        PW[pc, u] += a
    for pc, ec, a in ENGLISH_TERMS:
        PW[pc] += a * w["fc2.weight"][ec]
        pb[pc] += a * w["fc2.bias"][ec]
    w["persian.W"] = PW
    w["persian.b"] = pb
    return w


if __name__ == "__main__":
    import numpy_forward as nf
    base = {k: v for k, v in np.load("base_weights.npz").items()}
    d = np.load("mnist_sample.npz")
    x, y = d["x"].astype(np.float32) / 255.0, d["y"]
    acc0 = (nf.forward(base, x).argmax(1) == y).mean()
    w = edit(base)
    out = nf.forward(w, x, return_all=True)
    acc1 = (out["english_logits"].argmax(1) == y).mean()
    print(f"English acc on mnist_sample: base {acc0:.4f}  edited {acc1:.4f}")
    print("persian_logits shape:", out["persian_logits"].shape)
    print("new shapes:", {k: v.shape for k, v in w.items()})
