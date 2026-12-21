import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "out"

def sentences():
    return json.loads((HERE / "sentences.json").read_text(encoding="utf-8"))

def median_f0(x: np.ndarray, sr: int) -> float:
    """Rough median pitch (Hz) by autocorrelation over voiced 40 ms frames."""
    n = int(0.04 * sr); hop = n // 2; f0s = []
    for i in range(0, len(x) - n, hop):
        f = x[i:i + n] - x[i:i + n].mean()
        if np.sqrt((f ** 2).mean()) < 0.02 * (np.abs(x).max() + 1e-9):
            continue
        ac = np.correlate(f, f, "full")[n - 1:]
        lo, hi = int(sr / 400), int(sr / 70)
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.3 * ac[0]:
            f0s.append(sr / k)
    return float(np.median(f0s)) if f0s else 0.0
