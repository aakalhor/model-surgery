"""Size recipes (per-layer MLP keep counts etc.) and exact parameter count of a recipe without running the model."""
import numpy as np, mk
C = mk.FA['mog.component.count']
ORDER = [int(j) for j in np.argsort(-C, kind='stable')]          # palette components, most picked first

def topc(n):
    return sorted(ORDER[:n])

FULL = 500036130
def count(spec):
    """exact count: every MLP unit costs 3*width (formers, trunk) or 2*512 (mimi); a palette component 82,944;
    a dropped mimi layer its whole 3,153,920 (+ layer scales/norms 3,072)."""
    n = FULL
    comps = spec.get('comp', None)
    if comps is not None:
        n -= (1024 - len(comps)) * 82944
    dropped = spec.get('drop_layers', {})
    for part, ns in spec.get('mlp', {}).items():
        for i, k in enumerate(ns):
            if i in dropped.get(part, []) or k is None: continue
            full = 2048 if part == 'mimi_tr' else 4096
            if k < full:
                n -= (full - k) * (1024 if part == 'mimi_tr' else 3072)
                n += 512 if part == 'mimi_tr' else 1024      # the added bias vector is counted
    n -= len(dropped.get('mimi_tr', [])) * (1536*512 + 512*512 + 2*2048*512 + 6*512)
    return n
