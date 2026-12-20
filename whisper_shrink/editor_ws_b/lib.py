"""Shared analysis helpers (analysis only; shrink.py does not import this).

- vocab_keep(): token ids kept (Arabic-script-capable byte tokens + digits/punctuation + needed specials)
- unit_scores(part, i): per-unit removal-cost proxy for FFN units
- comp(part, i, kept): the ffn_mean compensation vector, computed exactly as tools/activity.py comp does
"""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model" / "model.safetensors"
_fa = None
def fa():
    global _fa
    if _fa is None:
        _fa = dict(np.load(HERE / "stats" / "fa_practice.npz"))
    return _fa

def tensor(name):
    with safe_open(str(MODEL), framework="pt") as f:
        return f.get_tensor(name).float().numpy()

SPECIAL_KEEP = [50256, 50257, 50258, 50300, 50359, 50360, 50361, 50362, 50363, 50364]

def vocab_keep():
    vocab = json.load(open(HERE / "model" / "vocab.json", encoding="utf-8"))
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    bdec = {chr(c): b for b, c in zip(bs, cs)}
    punct = set(b" 0123456789.,:;!?%-()\"'/")
    keep = []
    for t, i in vocab.items():
        if i >= 50256:
            continue
        b = bytes(bdec[c] for c in t)
        b2 = b.replace(b"\xe2\x80\x8c", b"").replace(b"\xe2\x80\x8d", b"")
        if all(x in punct for x in b2) and len(b2) > 0:
            keep.append(i); continue
        if all(x == 0x20 or 0xD8 <= x <= 0xDB or 0x80 <= x <= 0xBF for x in b2):
            keep.append(i)
    cnt = fa()["tokens.count"]
    keep = sorted(set(keep) | set(int(i) for i in np.nonzero(cnt)[0]) | set(SPECIAL_KEEP))
    return keep

_cache = {}
def w2norm(part, i):
    """Column norms of fc2.weight, cached in w2norms.npz (derived from weights only)."""
    p = HERE / "w2norms.npz"
    if not _cache:
        if p.exists():
            _cache.update(dict(np.load(p)))
        else:
            for pt in ("encoder", "decoder"):
                for l in range(32):
                    w = tensor(f"model.{pt}.layers.{l}.fc2.weight")
                    _cache[f"{pt}.{l}"] = np.linalg.norm(w.astype(np.float64), axis=0).astype(np.float32)
            np.savez(p, **_cache)
    return _cache[f"{part}.{i}"]

def unit_std_proxy(part, i):
    """Proxy for the std of a unit's GELU output on Farsi from (mean_act, mean_abs, fire_rate).
    pos = E[a+], neg = E[a-]; the positive part, concentrated on a fraction p of positions, has
    E[a+^2] >= pos^2/p, likewise E[a-^2] >= neg^2/(1-p) (two-point lower bound on the variance); the negative
    part lives in [0, 0.17] (GELU's floor), so a small extra term covers its spread away from 0 / the floor."""
    f = fa()
    m = f[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
    a = f[f"{part}.{i}.ffn.mean_abs"].astype(np.float64)
    p = f[f"{part}.{i}.ffn.fire_rate"].astype(np.float64)
    pos = (a + m) / 2; neg = (a - m) / 2
    var = pos ** 2 / np.maximum(p, 1e-4) + neg ** 2 / np.maximum(1 - p, 1e-4) - m ** 2 + (0.1 * np.minimum(neg, np.maximum(0.17 - neg, 0.0))) ** 2
    return np.sqrt(np.maximum(var, 1e-12))

_g = {}
def unit_scores(part, i):
    """Removal cost of a unit = (estimated std of its output on Farsi, gscore.py) x ||fc2 column||."""
    if not _g:
        _g.update(dict(np.load(HERE / "gstd.npz")))
    return _g[f"{part}.{i}"].astype(np.float64) * w2norm(part, i)

def comp(part, i, kept):
    w = tensor(f"model.{part}.layers.{i}.fc2.weight")
    m = fa()[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
    removed = np.array(sorted(set(range(w.shape[1])) - set(kept)), dtype=np.int64)
    v = (w[:, removed].astype(np.float64) @ m[removed]).astype(np.float32)
    return [float(x) for x in v]

D, F, H, V = 1280, 5120, 20, 51866
def count(cuts):
    """Predicted parameter count of a cut model (weights+biases, k_proj has no bias)."""
    de = cuts.get("drop_layers", {})
    tot = 128 * 3 * D + D + D * D * 3 + D + 1500 * D + 448 * D + 4 * D  # convs, positions, final norms
    tot += len(cuts.get("vocab", range(V))) * D
    for part in ("encoder", "decoder"):
        for i in range(32):
            if i in de.get(part, []):
                continue
            kinds = ["self"] + (["cross"] if part == "decoder" else [])
            for k in kinds:
                h = len(cuts.get("heads", {}).get(f"{part}.{i}.{k}", range(H)))
                tot += h * 64 * (4 * D + 3) + D + 2 * D  # q,k,v,out + out bias + layernorm
            u = len(cuts.get("ffn", {}).get(f"{part}.{i}", range(F)))
            tot += u * (2 * D + 1) + D + 2 * D
    return tot
FULL = None
