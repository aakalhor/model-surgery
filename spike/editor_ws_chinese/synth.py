"""My own stroke-model drawings of the ten numerals (from the text description + what the photos showed),
with random writer-like jitter. Used ONLY as an independent sanity test of the hand-written rules
(never to set weights)."""
import numpy as np
from PIL import Image, ImageDraw
from lib_analysis import preprocess

S = {
 0: dict(asp=(0.55, 0.8), strokes=[[(0.3, 0.06), (0.7, 0.06)], [(0.2, 0.2), (0.8, 0.18), (0.76, 0.3)], [(0.2, 0.2), (0.18, 0.3)], [(0.5, 0.06), (0.5, 0.38)],
     [(0.3, 0.26), (0.38, 0.3)], [(0.32, 0.36), (0.4, 0.4)], [(0.6, 0.26), (0.68, 0.3)], [(0.6, 0.36), (0.68, 0.4)],
     [(0.5, 0.45), (0.15, 0.66)], [(0.5, 0.45), (0.85, 0.66)], [(0.42, 0.62), (0.56, 0.65)], [(0.3, 0.75), (0.7, 0.74), (0.55, 0.85)], [(0.5, 0.8), (0.5, 0.98)]]),
 1: dict(asp=(1.0, 1.0), strokes=[[(0.0, 0.55), (0.5, 0.5), (1.0, 0.47)]]),
 2: dict(asp=(1.0, 0.55), strokes=[[(0.25, 0.1), (0.7, 0.06)], [(0.0, 0.95), (1.0, 0.9)]]),
 3: dict(asp=(1.0, 0.8), strokes=[[(0.15, 0.08), (0.8, 0.04)], [(0.25, 0.5), (0.7, 0.46)], [(0.0, 0.96), (1.0, 0.92)]]),
 4: dict(asp=(1.0, 0.8), strokes=[[(0.05, 0.12), (0.1, 0.88)], [(0.05, 0.12), (0.95, 0.1), (0.9, 0.88)], [(0.1, 0.88), (0.9, 0.86)],
     [(0.38, 0.12), (0.36, 0.4), (0.25, 0.58)], [(0.62, 0.12), (0.62, 0.5), (0.78, 0.55)]]),
 5: dict(asp=(1.0, 0.9), strokes=[[(0.15, 0.07), (0.85, 0.04)], [(0.45, 0.07), (0.33, 0.93)], [(0.2, 0.48), (0.75, 0.44), (0.72, 0.93)], [(0.0, 0.95), (1.0, 0.92)]]),
 6: dict(asp=(1.0, 0.95), strokes=[[(0.45, 0.04), (0.55, 0.2)], [(0.0, 0.4), (1.0, 0.34)], [(0.38, 0.55), (0.15, 0.96)], [(0.62, 0.55), (0.85, 0.96)]]),
 7: dict(asp=(1.0, 0.9), strokes=[[(0.0, 0.52), (1.0, 0.3)], [(0.4, 0.04), (0.4, 0.8), (0.5, 0.92), (0.93, 0.92), (0.97, 0.74)]]),
 8: dict(asp=(1.0, 0.85), strokes=[[(0.4, 0.2), (0.3, 0.6), (0.04, 0.92)], [(0.5, 0.08), (0.65, 0.55), (0.98, 0.9)]]),
 9: dict(asp=(1.0, 0.95), strokes=[[(0.4, 0.04), (0.38, 0.5), (0.05, 0.96)], [(0.1, 0.38), (0.7, 0.28), (0.68, 0.8), (0.75, 0.92), (0.95, 0.92), (0.98, 0.74)]]),
}

def draw(c, rng):
    spec = S[c]
    ax, ay = spec["asp"]
    ax *= rng.uniform(0.85, 1.15); ay *= rng.uniform(0.8, 1.2)
    th = rng.uniform(4, 11)      # thickness on a 100px glyph -> ~1..2.5px after scaling to 20
    ang = np.deg2rad(rng.uniform(-6, 6)); sh = rng.uniform(-0.12, 0.12)
    im = Image.new("L", (200, 200), 0); d = ImageDraw.Draw(im)
    jit = 0.035
    for st in spec["strokes"]:
        pts = []
        off = rng.normal(0, jit, 2)   # whole-stroke displacement
        for (x, y) in st:
            x, y = x + off[0] + rng.normal(0, jit / 2), y + off[1] + rng.normal(0, jit / 2)
            x, y = (x - 0.5) * ax, (y - 0.5) * ay
            x = x + sh * y
            x, y = x * np.cos(ang) - y * np.sin(ang), x * np.sin(ang) + y * np.cos(ang)
            pts.append((100 + 100 * x, 100 + 100 * y))
        w = int(round(th * rng.uniform(0.8, 1.2)))
        d.line(pts, fill=255, width=w, joint="curve")
        for p in pts:
            d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=255)
    a = np.asarray(im.resize((50, 50), Image.BILINEAR), np.float32) / 255.0
    return preprocess(a * rng.uniform(0.75, 1.0))

def synth_set(n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = np.stack([draw(c, rng) for c in range(10) for _ in range(n)])
    Y = np.repeat(np.arange(10), n)
    return X, Y

if __name__ == "__main__":
    X, Y = synth_set(10, 1)
    sheet = np.zeros((280, 280), np.float32)
    for i in range(100):
        sheet[Y[i] * 28:(Y[i] + 1) * 28, (i % 10) * 28:(i % 10 + 1) * 28] = X[i]
    Image.fromarray((sheet * 255).astype(np.uint8)).resize((840, 840), Image.NEAREST).save("synth_sheet.png")
