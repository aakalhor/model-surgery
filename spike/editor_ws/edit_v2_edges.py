"""edit(weights) -> weights with a hand-written Persian-digit head.

Everything here is set by hand from reasoning about strokes (see NOTES.md). No weight is fitted
to any image. Pure numpy, deterministic.

Pipeline added to the network (English path untouched):
  conv1 +1 channel   INK (copies the pixel)
  conv2 +6 channels  INK / VERT / HORZ / DIAG/ / DIAG\\ / SOLID, read only from INK (hand kernels)
  fc1  +150 units    one unit per (new channel, 5x5 pool2 cell): "feature X at cell (r,c)"
  fc1  +K units      a few hand-thresholded "concept" units (see CONCEPTS)
  persian head       hand-written 5x5 templates per class over those units, plus a few
                     English-logit terms (English logits are linear in fc1, so this is a
                     hand-chosen combination of existing fc1 units).
"""
import numpy as np

CH = ["INK", "VERT", "HORZ", "DIAG/", "DIAG\\", "SOLID", "CUP", "PEAK"]

# new conv1 channels (appended after the 16 originals)
C1 = ["INK", "V+", "V-", "H+", "H-", "B+", "B-", "S+", "S-"]
#  INK   : the pixel itself
#  V+/V- : Sobel-x, both signs (left / right edge of a vertical stroke)
#  H+/H- : Sobel-y, both signs (top / bottom edge of a horizontal stroke)
#  B+/B- : diagonal Sobel for edges running like '\\'
#  S+/S- : diagonal Sobel for edges running like '/'
# Using edges (not ink) makes the orientation channels independent of pen thickness.
EDGE_BIAS = -0.15   # ignore faint anti-aliasing gradients


def conv1_kernels():
    sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float) / 4
    sy = sx.T.copy()
    sb = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], float) / 4   # top-right minus bottom-left
    ss = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], float) / 4   # top-left minus bottom-right
    ink = np.zeros((3, 3)); ink[1, 1] = 1
    K = {"INK": ink, "V+": sx, "V-": -sx, "H+": sy, "H-": -sy, "B+": sb, "B-": -sb, "S+": ss, "S-": -ss}
    b = {k: (0.0 if k == "INK" else EDGE_BIAS) for k in K}
    return K, b


def conv2_kernels():
    """Each new conv2 channel = dict {conv1-channel-name: 3x3 kernel}, bias."""
    K, b = {}, {}
    z = lambda: np.zeros((3, 3))
    # centre-weighted window: keeps orientation evidence localised to the cell (less bleeding
    # into neighbouring pool2 cells than a flat 3x3 sum)
    one = np.array([[0.25, 0.5, 0.25], [0.5, 1, 0.5], [0.25, 0.5, 0.25]]) / 3.0
    c = z(); c[1, 1] = 1.0
    K["INK"], b["INK"] = {"INK": c}, 0.0
    # orientation by opponency of edge energies summed over the 3x3 window (6x6 px)
    # x1.5 on the opposing energy so steep diagonals (V/Lambda arms) do not count as vertical
    K["VERT"] = {"V+": one, "V-": one, "H+": -1.5 * one, "H-": -1.5 * one}
    K["HORZ"] = {"V+": -1.5 * one, "V-": -1.5 * one, "H+": one, "H-": one}
    K["DIAG\\"] = {"B+": one, "B-": one, "S+": -one, "S-": -one}
    K["DIAG/"] = {"B+": -one, "B-": -one, "S+": one, "S-": one}
    for k in ["VERT", "HORZ", "DIAG\\", "DIAG/"]:
        b[k] = -0.3
    K["SOLID"], b["SOLID"] = {"INK": np.ones((3, 3))}, -7.5   # all 9 pool1 cells inked = filled area
    # small V / cup opening upward: '\\' edges in the left column (upper 2 rows), '/' edges in the
    # right column (upper 2 rows); a single straight diagonal only satisfies one side.
    L = z(); L[0:2, 0] = 1.0 / 3
    R = z(); R[0:2, 2] = 1.0 / 3
    K["CUP"] = {"B+": L - R, "B-": L - R, "S+": R - L, "S-": R - L}
    # small Lambda / tooth: '/' edges in the left column (lower 2 rows), '\\' in the right column
    L2 = z(); L2[1:3, 0] = 1.0 / 3
    R2 = z(); R2[1:3, 2] = 1.0 / 3
    K["PEAK"] = {"S+": L2 - R2, "S-": L2 - R2, "B+": R2 - L2, "B-": R2 - L2}
    b["CUP"] = b["PEAK"] = -0.6
    return K, b


def add_feature_units(w):
    w = {k: np.asarray(v, np.float32).copy() for k, v in w.items()}
    K1, B1 = conv1_kernels()
    n_old1 = w["conv1.weight"].shape[0]
    new1 = np.stack([K1[n][None] for n in C1]).astype(np.float32)
    w["conv1.weight"] = np.concatenate([w["conv1.weight"], new1], 0)
    w["conv1.bias"] = np.concatenate([w["conv1.bias"], [B1[n] for n in C1]]).astype(np.float32)
    n1 = w["conv1.weight"].shape[0]
    c2w, c2b = w["conv2.weight"], w["conv2.bias"]
    O = c2w.shape[0]
    c2w = np.concatenate([c2w, np.zeros((O, len(C1), 3, 3), np.float32)], 1)  # old ch ignore new
    K, B = conv2_kernels()
    new = np.zeros((len(CH), n1, 3, 3), np.float32)
    nb = np.zeros(len(CH), np.float32)
    for i, name in enumerate(CH):
        for src, ker in K[name].items():
            new[i, n_old1 + C1.index(src)] = ker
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
    0: {  # filled blob / thick ring: the only class with large filled areas
        "SOLID": ALL("*"),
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
            . ~ ~ - -
            . ~ ~ - -
            . ~ ~ - .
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
            ~ + + + ~"""),
        "VERT": grid("""
            . . . . .
            . . . . .
            . o . o .
            . o . o .
            . . . . ."""),
        "HORZ": grid("""
            . + + + .
            . . . . .
            . . . . .
            . . . . .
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
# which has no closed loop); English 5 = open top part with bends (probe: drawn 4s score E5>E9); English 7 = top bar with a descending stroke (= Persian 6);
# English 0 = a closed ring (supports 5).
ENGLISH_TERMS = [(1, 1, 0.5), (9, 9, 0.5), (4, 9, -0.3), (4, 5, 0.3), (5, 0, 0.2), (6, 7, 0.5)]

# per-class bias (hand-set; see NOTES). Persian 4's template is deliberately sparse (its zigzag is
# finer than the 5x5 grid), while the 9 template also collects the 3-4 INK cells of the compact
# top part that 4 and 9 share; +3 compensates for those shared cells so the English loop
# evidence (E9 vs E5) decides between them.
BIAS = np.zeros(10)
BIAS[4] = 0.0



# per-channel scale applied to every template. INK is down-weighted: ink position is the least
# specific cue (every digit has lots of ink in the middle columns), stroke orientation is more
# informative and independent of pen thickness.
CH_SCALE = {}
# channels whose templates are made zero-sum, so a class does not win just because its template
# has more positive cells (more ink / strokes anywhere would otherwise raise every such class)
ZERO_MEAN = set()


def edit(weights):
    w, H, nin_old = add_feature_units(weights)
    F = w["fc1.weight"].shape[0]
    PW = np.zeros((10, F), np.float32)
    for c, chans in TEMPL.items():
        for ch, g in chans.items():
            if ch in ZERO_MEAN:
                g = g - g.mean()   # contrast template: score = ink/stroke where expected vs elsewhere
            for r in range(5):
                for col in range(5):
                    PW[c, fi(H, ch, r, col)] += g[r, col] * CH_SCALE.get(ch, 1.0)
    pb = BIAS.astype(np.float32).copy()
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
