"""SPIKE (throwaway). Build MNIST-style caches for Devanagari (UCI DHCD) and Chinese numerals (Newcastle).

Both CC BY 4.0. Outputs data/processed/{devanagari,chinese}.npz with x_pool/y_pool (source of the
few example photos and baselines) and x_test/y_test (scoring only).
- Devanagari: pool = official Train split, test = official Test split (writer ids not available).
- Chinese: writer-disjoint. Writers 1-20 = pool, writers 21-100 = test. Only codes 1-10 (digits 0-9).
"""
import glob
import io
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from data import to_mnist_style, RAW, PROC


def clean(a, floor=40):
    a = a.astype(np.float32)
    a[a < floor] = 0
    if a.max() > 0:
        a = a / a.max() * 255
    return a.astype(np.uint8)


def thicken(a, it):
    """3x3 max filter, `it` times (pure numpy)."""
    for _ in range(it):
        p = np.pad(a, 1)
        a = np.max(np.stack([p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)]), 0)
    return a


def build_devanagari():
    z = zipfile.ZipFile(RAW / "devanagari" / "dhcd.zip")
    out = {"pool": ([], []), "test": ([], [])}
    for n in z.namelist():
        m = re.search(r"/(Train|Test)/digit_(\d)/[^/]+\.png$", n)
        if not m:
            continue
        a = np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L"))
        a = a[2:-2, 2:-2]  # DHCD has a 2 px blank frame
        key = "pool" if m.group(1) == "Train" else "test"
        out[key][0].append(to_mnist_style(clean(a)))
        out[key][1].append(int(m.group(2)))
    save("devanagari", out)


def build_chinese():
    out = {"pool": ([], []), "test": ([], [])}
    for f in glob.glob(str(RAW / "chinese" / "raw" / "Raw Dataset" / "*.jpg")):
        writer, _sample, code = map(int, re.search(r"\{(\d+),(\d+),(\d+)\}", f).groups())
        if not 1 <= code <= 10:
            continue  # 11-15 are 10, 100, 1000, 10^4, 10^8
        a = np.asarray(Image.open(f).convert("L"))
        a = thicken(clean(a), 1)  # pen strokes are ~1-2 px at 64 px; MNIST strokes are ~10-15% of glyph size
        key = "pool" if writer <= 20 else "test"
        out[key][0].append(to_mnist_style(clean(a)))
        out[key][1].append(code - 1)
    save("chinese", out)


def save(name, out):
    arr = {}
    for k, (x, y) in out.items():
        arr[f"x_{k}"], arr[f"y_{k}"] = np.stack(x), np.array(y, dtype=np.int64)
        print(name, k, arr[f"x_{k}"].shape, np.bincount(arr[f"y_{k}"]))
    np.savez_compressed(PROC / f"{name}.npz", **arr)


if __name__ == "__main__":
    build_devanagari()
    build_chinese()
