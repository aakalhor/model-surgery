"""Hand-built new units (no data fitting). Shared by edit.py and the analysis scripts.

New conv1 channel 16 = INK: copies the pixel (centre tap 1, bias 0).
New conv2 channels read ONLY that INK channel (pool1, 13x13 map, 2x2 max of pixels):
  INK   : centre tap                     -> coarse "is there ink here"
  VERT  : centre column +1, side columns -0.5, bias -0.5   -> vertical stroke
  HORZ  : transpose of VERT                                 -> horizontal stroke
  DIAG/ : rising diagonal (bottom-left to top-right)        -> '/' stroke
  DIAG\\ : falling diagonal                                  -> '\\' stroke
  SOLID : all 9 taps +1, bias -7.5                          -> area completely filled with ink (blob)
After ReLU + 2x2 max-pool each gives a 5x5 map. Every one of the 6x25 pool2 cells is copied
into its own new fc1 unit (one-hot row, bias 0), so the Persian head can read
"feature X at grid cell (r, c)" directly.
"""
import numpy as np

CH = ["INK", "VERT", "HORZ", "DIAG/", "DIAG\\", "SOLID"]


def conv2_kernels():
    K = {}
    b = {}
    k = np.zeros((3, 3)); k[1, 1] = 1.0
    K["INK"], b["INK"] = k, 0.0
    k = np.array([[-0.5, 1, -0.5]] * 3, float)
    K["VERT"], b["VERT"] = k, -0.5
    K["HORZ"], b["HORZ"] = k.T.copy(), -0.5
    # '/' runs from bottom-left (2,0) to top-right (0,2)
    k = np.full((3, 3), -0.25); k[0, 2] = k[1, 1] = k[2, 0] = 1.0; k[0, 0] = k[2, 2] = -1.0
    K["DIAG/"], b["DIAG/"] = k, -1.0
    k = np.full((3, 3), -0.25); k[0, 0] = k[1, 1] = k[2, 2] = 1.0; k[0, 2] = k[2, 0] = -1.0
    K["DIAG\\"], b["DIAG\\"] = k, -1.0
    K["SOLID"], b["SOLID"] = np.ones((3, 3)), -7.5
    return K, b


def add_feature_units(w):
    """Returns new weights dict with INK conv1 channel, 6 new conv2 channels and 150 new fc1 units.
    English path is untouched: old conv2 channels get 0 weight from the new conv1 channel, old fc1
    units get 0 weight from the new pool2 channels, fc2 gets 0 columns for the new fc1 units."""
    w = {k: v.copy() for k, v in w.items()}
    # conv1: add INK channel
    c1w, c1b = w["conv1.weight"], w["conv1.bias"]
    ink = np.zeros((1, 1, 3, 3), np.float32); ink[0, 0, 1, 1] = 1.0
    w["conv1.weight"] = np.concatenate([c1w, ink], 0)
    w["conv1.bias"] = np.concatenate([c1b, [0.0]]).astype(np.float32)
    n1 = w["conv1.weight"].shape[0]  # 17
    # conv2: old channels get a zero input slice for the INK channel
    c2w, c2b = w["conv2.weight"], w["conv2.bias"]
    O = c2w.shape[0]
    c2w = np.concatenate([c2w, np.zeros((O, 1, 3, 3), np.float32)], 1)
    K, B = conv2_kernels()
    new = np.zeros((len(CH), n1, 3, 3), np.float32)
    nb = np.zeros(len(CH), np.float32)
    for i, name in enumerate(CH):
        new[i, n1 - 1] = K[name]
        nb[i] = B[name]
    w["conv2.weight"] = np.concatenate([c2w, new], 0)
    w["conv2.bias"] = np.concatenate([c2b, nb]).astype(np.float32)
    # fc1: input grows from 32*25 to 38*25 (channel-major flatten: index = ch*25 + r*5 + c)
    f1w, f1b = w["fc1.weight"], w["fc1.bias"]
    H = f1w.shape[0]
    nin_old = f1w.shape[1]
    nnew_in = len(CH) * 25
    f1w = np.concatenate([f1w, np.zeros((H, nnew_in), np.float32)], 1)
    rows = np.zeros((nnew_in, nin_old + nnew_in), np.float32)
    for j in range(nnew_in):
        rows[j, nin_old + j] = 1.0
    w["fc1.weight"] = np.concatenate([f1w, rows], 0)
    w["fc1.bias"] = np.concatenate([f1b, np.zeros(nnew_in, np.float32)]).astype(np.float32)
    w["fc2.weight"] = np.concatenate([w["fc2.weight"], np.zeros((10, nnew_in), np.float32)], 1)
    return w, H  # H = index of first new fc1 unit


def feat_index(H, ch, r, c):
    return H + CH.index(ch) * 25 + r * 5 + c
