"""Reference forward pass of the base network in pure numpy. You may import and use this.

Input images: float array (N, 28, 28) in [0, 1], white digit on black background,
preprocessed MNIST-style: the digit's bounding box is scaled (keeping aspect ratio) so its
longer side is 20 px, pasted into a 28x28 canvas, then shifted so its center of mass is at
the canvas center. NOTE: this means every digit, however small in the original handwriting,
is scaled up to fill a 20 px box.
"""
import numpy as np


def conv2d(x, w, b):
    # x: (N, C, H, W), w: (O, C, 3, 3) valid conv, stride 1
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    oh, ow = H - kh + 1, W - kw + 1
    cols = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))  # N,C,oh,ow,kh,kw
    return np.einsum("nchwij,ocij->nohw", cols, w, optimize=True) + b[None, :, None, None]


def maxpool2(x):
    N, C, H, W = x.shape
    H2, W2 = H // 2, W // 2
    return x[:, :, :H2 * 2, :W2 * 2].reshape(N, C, H2, 2, W2, 2).max(axis=(3, 5))


def relu(x):
    return np.maximum(x, 0)


def forward(weights, images, return_all=False):
    """weights: dict of arrays (names as in base_weights.npz). images: (N,28,28) in [0,1].
    Returns English logits (N,10); with return_all=True also a dict of intermediate activations.
    If weights contains 'persian.W' (10, F) and 'persian.b' (10,), also returns Persian logits
    computed from the fc1 features (same features the English head reads)."""
    x = images[:, None].astype(np.float32)
    a1 = relu(conv2d(x, weights["conv1.weight"], weights["conv1.bias"]))
    p1 = maxpool2(a1)
    a2 = relu(conv2d(p1, weights["conv2.weight"], weights["conv2.bias"]))
    p2 = maxpool2(a2)
    f = relu(p2.reshape(len(x), -1) @ weights["fc1.weight"].T + weights["fc1.bias"])
    eng = f @ weights["fc2.weight"].T + weights["fc2.bias"]
    out = {"conv1": a1, "pool1": p1, "conv2": a2, "pool2": p2, "fc1": f, "english_logits": eng}
    if "persian.W" in weights:
        out["persian_logits"] = f @ weights["persian.W"].T + weights["persian.b"]
    return out if return_all else eng
