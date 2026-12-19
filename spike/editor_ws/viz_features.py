"""Show the new hand-built 5x5 feature maps (INK, VERT, HORZ, DIAG/, DIAG\\, SOLID) for single
drawn primitives / Persian sketches and for a few MNIST digits, to check the units do what they
were designed to do."""
import sys
import numpy as np
from PIL import Image
from tools import load_base, load_mnist, fwd
from features import add_feature_units, CH
from persian_draw import sample


def maps(w2, H, imgs):
    f = fwd(w2, imgs)["fc1"][:, H:]
    return f.reshape(len(imgs), len(CH), 5, 5)


def panel(imgs, M, path, scale=4):
    """row per image: the image then 6 feature maps (each 5x5 upsampled to 28)."""
    n = len(imgs)
    P = np.zeros((n * 30, 7 * 30), np.float32) + 0.2
    for i in range(n):
        P[i * 30 + 1:i * 30 + 29, 1:29] = imgs[i]
        for j in range(len(CH)):
            m = M[i, j]
            m = m / (max(m.max(), 1e-6)) if j != 0 else np.clip(m, 0, 1)
            up = np.kron(m, np.ones((5, 5)))[:28, :28]
            big = np.zeros((28, 28)); big[1:26, 1:26] = up[:25, :25]
            P[i * 30 + 1:i * 30 + 29, (j + 1) * 30 + 1:(j + 1) * 30 + 29] = big
    Image.fromarray((P * 255).astype(np.uint8)).resize((P.shape[1] * scale, P.shape[0] * scale),
                                                         Image.NEAREST).save(path)


if __name__ == "__main__":
    np.set_printoptions(precision=1, suppress=True, linewidth=160)
    w2, H = add_feature_units(load_base())
    imgs = np.concatenate([sample(c, 1, seed=5) for c in range(10)])
    M = maps(w2, H, imgs)
    panel(imgs, M, "viz_features_persian.png")
    for c in range(10):
        print("persian", c)
        for j, n in enumerate(CH):
            print(f"  {n:6s}", M[c, j].round(1).tolist())
    x, y = load_mnist()
    idx = [np.where(y == k)[0][0] for k in range(10)]
    panel(x[idx], maps(w2, H, x[idx]), "viz_features_mnist.png")
