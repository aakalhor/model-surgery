"""Hand-written weight edit: gives the English-digit CNN a Chinese-numeral head.

No data is loaded here and nothing is fitted. Every number below is a decision written by hand
(see NOTES.md for the reasoning).  Structure:

  pool2 (32 ch x 5 x 5)  --new fc1 rows-->  hand-built "stroke geometry" units  --new.W-->  10 Chinese classes

The 128 original fc1 units and the English head are untouched (fc2 gets zero columns for new units),
so English behaviour is bit-for-bit unchanged.
"""
import numpy as np

# ---- which conv2 channels detect which stroke orientation (found with drawn stroke probes) ----
GROUPS = {
    "H": [14, 19],       # horizontal bars: fire on horizontal strokes, exactly 0 on vertical ones
    "V": [0, 25, 11],    # vertical / steep strokes: ~0 on horizontal bars
    "S": [20, 13, 24],   # "/" diagonals (left-falling strokes)
    "B": [7, 31, 18],    # "\" diagonals (right-falling strokes)
}
ALL = ["H", "V", "S", "B"]
R = list(range(5))


def region(groups, rows, cols, coef=1.0):
    """fc1 weight row (800,) that sums the given channel groups over a block of the 5x5 pool2 grid."""
    w = np.zeros((32, 5, 5), np.float32)
    if isinstance(groups, str):
        groups = [groups]
    for g in groups:
        for ch in GROUPS[g]:
            for r in rows:
                for c in cols:
                    w[ch, r, c] += coef
    return w.reshape(-1)


def build_units():
    """Returns ordered dict name -> fc1 weight row. All are sums of non-negative pool2 activations
    (so the ReLU is the identity) except the 'd_' units, which are ReLU(a - b) and are used in the head
    to form min(a, b) = a - ReLU(a - b)  (a hand-made AND of two stroke detectors)."""
    U = {}
    U["T"] = region(ALL, R, R)                      # total stroke activity: used as a scale-free "bias"
    for r in R:
        U[f"Hr{r}"] = region("H", [r], R)           # horizontal ink in grid row r
    for c in R:
        U[f"Vc{c}"] = region("V", R, [c])           # vertical ink in grid column c
    for c in R:
        U[f"Ac{c}"] = region(ALL, R, [c])           # any ink in column c
    for r in R:
        U[f"Ar{r}"] = region(ALL, [r], R)           # any ink in grid row r
    U["Vtot"] = region("V", R, R)
    U["Stot"] = region("S", R, R)
    U["Btot"] = region("B", R, R)
    U["VL"] = region("V", [1, 2], [0])              # left wall, upper part (rows 1-2: excludes hooks/feet)
    U["VR"] = region("V", [1, 2], [4])              # right wall, upper part
    U["Vbotc"] = region("V", [3, 4], [1, 2, 3])     # vertical ink in the lower centre
    U["Vmid"] = region("V", [1, 2, 3], [1, 2, 3])
    U["Hbl"] = region("H", [4], [0, 1])             # bottom bar, left part
    U["Hbr"] = region("H", [4], [3, 4])             # bottom bar / hook, right part
    U["Htl"] = region("H", [0, 1], [0, 1])          # top bar, left part
    U["Abl"] = region(ALL, [4], [0])                # any ink in bottom-left corner cell
    U["d_VL_VR"] = U["VL"] - U["VR"]                # ReLU(VL - VR)  -> min(VL,VR) = VL - this
    U["Blr"] = region("B", [2, 3, 4], [3, 4])       # right-falling stroke in the lower right (the long "na" of 8)
    U["Lgl"] = region(["V", "S"], [3, 4], [0, 1])   # left leg: steep or left-falling ink, lower left
    U["Lgr"] = region(["V", "B"], [3, 4], [3, 4])   # right leg: steep or right-falling ink, lower right
    U["d_Lgl_Lgr"] = U["Lgl"] - U["Lgr"]            # ReLU(Lgl - Lgr) -> min(Lgl,Lgr) = Lgl - this
    # "left-falling stroke reaches the bottom-left":  LF = 4*Abl + 1.5*Lgl - 0.06*T   (about +10..30 for 9, <= 3 for 7)
    #  (LF itself is formed in the head from Abl, Lgl and T; only the ReLU difference needs its own unit)
    LF = 4 * U["Abl"] + 1.5 * U["Lgl"] - 0.06 * U["T"]
    U["d_LF_hook"] = LF - 3 * (U["Hbr"] - U["Hbl"])        # ReLU(LF - 3*hook) -> min(LF, 3*hook) = LF - this
    U["d_H2_H4"] = U["Hr2"] - U["Hr4"]              # ReLU(Hr2 - Hr4) -> min(Hr2,Hr4) = Hr2 - this
    U["d_V1_V3"] = U["Vc1"] - U["Vc3"]              # ReLU(Vc1 - Vc3) -> min(Vc1,Vc3) = Vc1 - this
    return U


def build_head():
    """class -> {unit: weight}. Scores are homogeneous (no constant bias; 'T' plays the role of bias),
    so the decision does not depend on stroke darkness / thickness scale."""
    def add(d, names, w):
        for n in names:
            d[n] = d.get(n, 0.0) + w
        return d
    HR = ["Hr0", "Hr1", "Hr2", "Hr3", "Hr4"]
    Hd = {c: {} for c in range(10)}
    # 0 (ling): tall, narrow, dense -> ink in the centre columns, none at the left/right edges, few long bars
    add(Hd[0], ["Ac2"], 1.0); add(Hd[0], ["Ac1", "Ac3"], 0.5); add(Hd[0], ["Ac0", "Ac4"], -1.5); add(Hd[0], HR, -0.5); add(Hd[0], ["Hr1", "Hr2"], -1.0); add(Hd[0], ["Vc2"], 0.5); add(Hd[0], ["T"], -0.12)
    # 1 (yi): one bar in the middle rows; nothing above/below
    add(Hd[1], ["Hr2", "Hr3"], 1.0); add(Hd[1], ["Ar0", "Ar4"], -1.5); add(Hd[1], ["Hr0", "Hr1"], -1.5); add(Hd[1], ["Hr4"], -0.7); add(Hd[1], ["Vtot"], -0.5)
    # 2 (er): an upper bar and a lower bar, NO middle bar, no verticals
    add(Hd[2], ["Hr0", "Hr1"], 1.0); add(Hd[2], ["Hr3", "Hr4"], 0.7); add(Hd[2], ["Hr2"], -3.0); add(Hd[2], ["Vtot"], -1.0)
    # 3 (san): top bar, middle bar AND bottom bar (min(Hr2,Hr4) = Hr2 - ReLU(Hr2-Hr4)), no verticals between
    add(Hd[3], ["Hr0"], 1.0); add(Hd[3], ["Hr2"], 2.5); add(Hd[3], ["d_H2_H4"], -2.5); add(Hd[3], ["Hr4"], 0.5); add(Hd[3], ["Hr3"], -1.0)
    add(Hd[3], ["Vtot"], -1.5); add(Hd[3], ["Vbotc"], -4.0)
    # 4 (si): a box = left wall AND right wall
    add(Hd[4], ["Vc0", "Vc4"], 2.0); add(Hd[4], ["VL"], 4.0); add(Hd[4], ["d_VL_VR"], -4.0); add(Hd[4], ["Hr1", "Hr2", "Hr3"], -1.0); add(Hd[4], ["T"], -0.2)
    # 5 (wu): full-width bottom bar (its LEFT part tells it from the 7/9 hook) + top bar + verticals in the lower centre; no side walls
    add(Hd[5], ["Hbl"], 3.0); add(Hd[5], ["Htl"], 2.0); add(Hd[5], ["Hr0"], 0.5); add(Hd[5], ["Vbotc"], 2.0); add(Hd[5], ["Vmid"], 0.5)
    add(Hd[5], ["Vc0", "Vc4"], -3.0); add(Hd[5], ["Vc3"], -2.0); add(Hd[5], ["Hr3"], -1.0); add(Hd[5], ["T"], -0.2)
    # 6 (liu): two legs (left AND right; as verticals in columns 1 and 3, or as splayed strokes in the lower corners),
    #          lid bar in the upper-middle rows, no hook, no top bar
    add(Hd[6], ["Vc1"], 3.5); add(Hd[6], ["d_V1_V3"], -3.5); add(Hd[6], ["Lgl"], 1.0); add(Hd[6], ["d_Lgl_Lgr"], -1.0)
    add(Hd[6], ["Hr1", "Hr2"], 1.0); add(Hd[6], ["Vbotc"], 1.0); add(Hd[6], ["Hbr"], -3.5); add(Hd[6], ["Hbl"], 3.0)
    add(Hd[6], ["Hr4"], -1.0); add(Hd[6], ["Hr3"], -0.5); add(Hd[6], ["Hr0"], -2.0); add(Hd[6], ["Vc2"], -1.0); add(Hd[6], ["T"], -0.14)
    # 7 (qi): hook = bottom bar on the right only (Hbr - Hbl), bar through the middle, stem;
    #         the bottom-left corner must be EMPTY (strong veto), no top bar
    add(Hd[7], ["Hbr"], 3.0); add(Hd[7], ["Hbl"], -3.0); add(Hd[7], ["Hr1", "Hr2", "Hr3"], 0.5); add(Hd[7], ["Vc1", "Vc2"], 0.5)
    add(Hd[7], ["Abl"], -3.0); add(Hd[7], ["Lgl"], -1.5); add(Hd[7], ["Hr0"], -3.0); add(Hd[7], ["Vc3"], -3.0); add(Hd[7], ["Htl"], -2.0); add(Hd[7], ["T"], -0.04)
    # 8 (ba): two steep strokes splaying apart to both sides; NO bar in the upper/middle rows; long right-falling foot;
    #         not a box (veto if left wall AND right wall)
    add(Hd[8], ["Vtot"], 1.0); add(Hd[8], ["Ac0", "Ac4"], 0.5); add(Hd[8], ["Blr"], 0.5); add(Hd[8], ["Hr0", "Hr1", "Hr2"], -3.0)
    add(Hd[8], ["Hr4"], -1.0); add(Hd[8], ["Hr3"], -0.5); add(Hd[8], ["VL"], -4.0); add(Hd[8], ["d_VL_VR"], 4.0); add(Hd[8], ["T"], -0.18)
    # 9 (jiu): hook on the bottom right AND ink in the bottom-left corner (end of the left-falling stroke):
    #          1.5 * min(LF, 3*(Hbr-Hbl)) with LF = 4*Abl + 1.5*Lgl - 0.06*T; plus verticals; no top bar; the bottom right is a flat hook, not a long "\" foot
    add(Hd[9], ["Abl"], 1.5 * 4.0); add(Hd[9], ["Lgl"], 1.5 * 1.5); add(Hd[9], ["T"], -1.5 * 0.06 + 0.04); add(Hd[9], ["d_LF_hook"], -1.5)
    add(Hd[9], ["Vmid", "Vc1"], 0.5); add(Hd[9], ["Blr"], -1.5); add(Hd[9], ["Hr2", "Hr3"], -0.5); add(Hd[9], ["Hr0"], -3.0); add(Hd[9], ["Htl"], -2.0)
    return Hd


def edit(weights):
    w = {k: np.array(v, copy=True) for k, v in weights.items()}
    U = build_units()
    names = UNIT_NAMES
    new_rows = np.stack([U[n] for n in names]).astype(np.float32)
    n_old = w["fc1.weight"].shape[0]
    w["fc1.weight"] = np.concatenate([w["fc1.weight"], new_rows], 0)
    w["fc1.bias"] = np.concatenate([w["fc1.bias"], np.zeros(len(names), np.float32)])
    # English head: zero weight on the new units -> English logits unchanged
    w["fc2.weight"] = np.concatenate([w["fc2.weight"], np.zeros((w["fc2.weight"].shape[0], len(names)), np.float32)], 1)
    Wn = np.zeros((10, n_old + len(names)), np.float32)
    for cls, d in build_head().items():
        for n, v in d.items():
            Wn[cls, n_old + names.index(n)] += v
    w["new.W"] = Wn
    w["new.b"] = np.zeros(10, np.float32)
    return w


def _used_units():
    """Only the units the head actually reads become fc1 rows (order as defined in build_units)."""
    used = {n for d in build_head().values() for n in d}
    return [n for n in build_units() if n in used]


UNIT_NAMES = _used_units()

if __name__ == "__main__":
    from numpy_forward import forward
    base = dict(np.load("base_weights.npz"))
    new = edit(base)
    m = np.load("mnist_sample.npz")
    x, y = m["x"].astype(np.float32) / 255.0, m["y"]
    a0 = (forward(base, x).argmax(1) == y).mean()
    out = forward(new, x, return_all=True)
    a1 = (out["english_logits"].argmax(1) == y).mean()
    print(f"English accuracy on mnist_sample: base {a0:.4f} -> edited {a1:.4f}")
    print("new_logits shape:", out["new_logits"].shape, "| fc1 width:", new["fc1.weight"].shape[0], "| new units:", len(UNIT_NAMES))
