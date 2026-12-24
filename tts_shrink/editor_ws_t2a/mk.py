"""Cut builder used for all probes and the final cuts.json.
Unit ranking: score_j = std_j * ||W_down[:, j]|| on the Farsi practice statistics (the output variance a unit
contributes once its mean is folded into the bias).  Compensation: the listed mlp_mean formula only."""
import json, sys
from pathlib import Path
import numpy as np
from safetensors import safe_open
sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from weights import _mlp, F

NL = {"phone_former": 6, "temp_former": 12, "dep_former": 2, "mimi_tr": 8, "mog.trunk": 3}
FA = dict(np.load(Path(__file__).resolve().parent / "stats" / "practice_fa.npz"))
SC = dict(np.load(Path(__file__).resolve().parent / "an_scores.npz"))
TOTAL = 500036130


def keep_units(part, i, frac):
    s = SC[f"{part}.{i}"]
    k = int(round(len(s) * frac))
    return sorted(np.argsort(-s)[:k].tolist())


def comp(part, i, kept):
    """W_down[:, removed] @ mean_act[removed]  (same formula as cutlib.compensation)."""
    ma = FA[f"{part}.{i}.mlp.mean_act"].astype(np.float32)
    removed = sorted(set(range(len(ma))) - set(kept))
    if not removed:
        return None
    with safe_open(str(F), framework="pt") as f:
        wd = f.get_tensor(_mlp(part, i)[2]).float().numpy()
    return (wd[:, removed] @ ma[removed]).astype(np.float32)


def build(mlp_frac=None, drop=None, comps=None, rank=None, q=None, kv=None, heads=None, compensate=True):
    """mlp_frac: {"temp_former": 0.5, "temp_former.3": 0.0, ...} (layer key overrides part key)."""
    cuts = {}
    drop = drop or {}
    if drop:
        cuts["drop_layers"] = drop
    mlp, bias = {}, {}
    for part, n in NL.items():
        for i in range(n):
            if i in drop.get(part, []):
                continue
            fr = (mlp_frac or {}).get(f"{part}.{i}", (mlp_frac or {}).get(part, 1.0))
            if fr >= 1.0:
                continue
            kept = keep_units(part, i, fr)
            mlp[f"{part}.{i}"] = kept
            if compensate:
                bias[f"{part}.{i}"] = [float(x) for x in comp(part, i, kept)]
    if mlp:
        cuts["mlp"] = mlp
    if bias:
        cuts["bias_add"] = bias
    if comps is not None:
        cuts["mog_components"] = sorted(int(c) for c in comps)
    if rank is not None:
        cuts["mog_rank"] = sorted(int(r) for r in rank)
    for k, v in (("q", q), ("kv", kv), ("heads", heads)):
        if v:
            cuts[k] = v
    return cuts


def top_components(n=None, min_count=1):
    c = FA["mog.component.count"]
    if n is None:
        return np.nonzero(c >= min_count)[0].tolist()
    return np.argsort(-c, kind="stable")[:n].tolist()


def save(name, cuts):
    Path(name).write_text(json.dumps(cuts))
    return name
