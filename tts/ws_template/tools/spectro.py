"""python tools/spectro.py a.wav [b.wav] [--out cmp.png]: side-by-side mel spectrograms."""
import argparse

import numpy as np
import soundfile as sf


def mel(audio, sr):
    import torch

    if sr != 24000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 24000)
        audio = resample_poly(audio, 24000 // g, sr // g)
    x = torch.as_tensor(np.asarray(audio, dtype=np.float32))
    spec = torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs()
    freqs = np.linspace(0, 12000, 513)
    m = lambda f: 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(0, m(12000), 82) / 2595) - 1)
    fb = np.stack([np.clip(np.minimum((freqs - pts[i]) / (pts[i + 1] - pts[i]),
                                      (pts[i + 2] - freqs) / (pts[i + 2] - pts[i + 1])), 0, None) for i in range(80)])
    return np.log(np.clip(fb @ spec.numpy(), 1e-5, None))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--out", default="spectro.png")
    a = ap.parse_args()
    fig, axes = plt.subplots(len(a.wavs), 1, figsize=(12, 3 * len(a.wavs)), squeeze=False)
    for ax, w in zip(axes[:, 0], a.wavs):
        x, sr = sf.read(w, dtype="float32")
        ax.imshow(mel(x, sr), origin="lower", aspect="auto", cmap="magma")
        ax.set_title(w)
    plt.tight_layout()
    plt.savefig(a.out, dpi=80)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
