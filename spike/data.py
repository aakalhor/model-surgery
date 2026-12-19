"""SPIKE (throwaway). Load MNIST idx files and HODA .cdb files into MNIST-style 28x28 arrays."""
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"


def read_idx(path):
    data = Path(path).read_bytes()
    magic = struct.unpack(">I", data[:4])[0]
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def read_hoda_cdb(path):
    """Parse a HODA .cdb file. Returns list of uint8 images (fg=255, bg=0) and labels."""
    data = Path(path).read_bytes()
    off = 0
    _yy, _m, _d, H, W = struct.unpack_from("<HBBBB", data, off); off += 6
    total = struct.unpack_from("<I", data, off)[0]; off += 4
    off += 128 * 4  # letter counts
    img_type = data[off]; off += 1
    off += 256 + 245  # comments + reserved
    normal = W > 0 and H > 0
    images, labels = [], []
    for _ in range(total):
        start = data[off]; off += 1
        assert start == 0xFF, f"bad record start byte {start} at {off}"
        label = data[off]; off += 1
        if not normal:
            W, H = data[off], data[off + 1]; off += 2
        _byte_count = struct.unpack_from("<H", data, off)[0]; off += 2
        img = np.zeros((H, W), dtype=np.uint8)
        if img_type == 0:
            for y in range(H):
                white, x = True, 0
                while x < W:
                    n = data[off]; off += 1
                    if not white:
                        img[y, x:x + n] = 255
                    white = not white
                    x += n
        else:
            img = np.frombuffer(data, np.uint8, W * H, off).reshape(H, W).copy(); off += W * H
        images.append(img)
        labels.append(label)
    return images, np.array(labels, dtype=np.int64)


def to_mnist_style(img):
    """Fit digit into 20x20 keeping aspect, paste in 28x28, shift center of mass to center (MNIST recipe)."""
    ys, xs = np.nonzero(img)
    if len(ys) == 0:
        return np.zeros((28, 28), np.uint8)
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = img.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray(img).resize((nw, nh), Image.LANCZOS), dtype=np.float32)
    small = np.clip(small, 0, 255)
    canvas = np.zeros((28, 28), np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    canvas[top:top + nh, left:left + nw] = small
    tot = canvas.sum()
    yy, xx = np.indices(canvas.shape)
    cy, cx = (yy * canvas).sum() / tot, (xx * canvas).sum() / tot
    dy, dx = int(round(13.5 - cy)), int(round(13.5 - cx))
    canvas = np.roll(np.roll(canvas, dy, axis=0), dx, axis=1)
    return canvas.astype(np.uint8)


def build_cache():
    PROC.mkdir(parents=True, exist_ok=True)
    m = RAW / "mnist"
    np.savez_compressed(
        PROC / "mnist.npz",
        x_train=read_idx(m / "train-images-idx3-ubyte"), y_train=read_idx(m / "train-labels-idx1-ubyte"),
        x_test=read_idx(m / "t10k-images-idx3-ubyte"), y_test=read_idx(m / "t10k-labels-idx1-ubyte"),
    )
    out = {}
    for name, fn in [("train", "Train_60000.cdb"), ("test", "Test_20000.cdb")]:
        imgs, labels = read_hoda_cdb(RAW / "hoda" / fn)
        out[f"x_{name}"] = np.stack([to_mnist_style(i) for i in imgs])
        out[f"y_{name}"] = labels
    np.savez_compressed(PROC / "hoda.npz", **out)
    for k, v in out.items():
        print("hoda", k, v.shape, v.dtype, (np.bincount(v) if k.startswith("y") else ""))


if __name__ == "__main__":
    build_cache()
