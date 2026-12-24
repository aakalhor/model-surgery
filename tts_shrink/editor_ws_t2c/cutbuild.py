"""Builds apply_cuts dictionaries from a short spec. Analysis/selection only: no fitting.

Unit score = (std of the unit's activation on Farsi speech frames) x (norm of its down-projection column).
After the allowed mlp_mean compensation, removing a unit leaves an output error whose RMS is exactly that
score, so score^2 is the output variance the unit carries. Units are ranked inside a part by
score^2 / (sum of score^2 in their layer), i.e. by the share of their own layer's output they carry, so
every layer loses about the same relative amount per removed parameter.
"""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open

WS = Path(__file__).resolve().parent
F = str(WS / "model" / "fixed_state.safetensors")
MIMI = "mimi.decoder_transformer.transformer.layers"
NL = {"phone_former": 6, "temp_former": 12, "dep_former": 2, "mimi_tr": 8, "mog.trunk": 3}
NU = {"phone_former": 4096, "temp_former": 4096, "dep_former": 4096, "mimi_tr": 2048, "mog.trunk": 4096}
_st = {}


def stats(name="practice_fa"):
    if name not in _st:
        _st[name] = dict(np.load(WS / "stats" / f"{name}.npz"))
    return _st[name]


def down_name(part, i):
    if part == "mimi_tr":
        return f"{MIMI}.{i}.linear2.weight"
    if part == "mog.trunk":
        return f"mog_head.mlp.{i}.down_proj.weight"
    return f"{part}.layers.{i}.mlp.w2.weight"


def tensor(name):
    with safe_open(F, framework="pt") as f:  # stored as bfloat16
        return f.get_tensor(name).float().numpy()


def down(part, i):
    return tensor(down_name(part, i))


_sc = {}


def colnorms():
    p = WS / "colnorms.npz"
    if p.exists():
        return dict(np.load(p))
    d = {}
    for part, n in NL.items():
        for i in range(n):
            w = down(part, i)
            if part == "mimi_tr":
                w = w * tensor(f"{MIMI}.{i}.layer_scale_2.scale")[:, None]
            d[f"{part}.{i}"] = np.linalg.norm(w, axis=0)
    np.savez(p, **d)
    return d


def score(part, i, extra=()):
    """std x column norm; `extra` names other stats sets whose std is max-ed in (robustness)."""
    cn = colnorms()[f"{part}.{i}"]
    sd = stats()[f"{part}.{i}.mlp.std"]
    for e in extra:
        sd = np.maximum(sd, stats(e)[f"{part}.{i}.mlp.std"])
    return sd * cn


def select(part, total_keep, layers=None, floor=0, per_layer=False):
    """Keep `total_keep` units over `layers` of `part`, ranked by share of own layer's output variance.
    per_layer=True keeps the same number in every layer instead."""
    layers = list(range(NL[part])) if layers is None else list(layers)
    sh = {}
    for i in layers:
        s2 = score(part, i) ** 2
        sh[i] = s2 / s2.sum()
    if per_layer:
        k = total_keep // len(layers)
        return {i: sorted(np.argsort(-sh[i])[:k].tolist()) for i in layers}
    keep = {i: set(np.argsort(-sh[i])[:floor].tolist()) for i in layers}
    cand = [(sh[i][j], i, j) for i in layers for j in range(NU[part]) if j not in keep[i]]
    cand.sort(reverse=True)
    need = total_keep - sum(len(v) for v in keep.values())
    for _, i, j in cand[:max(need, 0)]:
        keep[i].add(j)
    return {i: sorted(int(x) for x in keep[i]) for i in layers}


def comp(part, i, kept):
    """The allowed mlp_mean compensation: W_down[:, removed] @ mean_act[removed]."""
    removed = np.array(sorted(set(range(NU[part])) - set(kept)), dtype=np.int64)
    if len(removed) == 0:
        return None
    w = down(part, i)
    m = stats()[f"{part}.{i}.mlp.mean_act"].astype(np.float32)
    return w[:, removed].astype(np.float64) @ m[removed].astype(np.float64)


def components(n, mode="fa"):
    """Top-n palette components. mode 'fa': by Farsi pick count; ties and the tail are ordered by how
    often the same voice picks them in the other languages."""
    c = stats()["mog.component.count"].astype(np.float64)
    o = sum(stats(s)["mog.component.count"].astype(np.float64)
            for s in ("contrast_en_us", "contrast_hi_in", "contrast_tr_tr"))
    key = c * 1000 + o if mode == "fa" else c / c.sum() + o / o.sum()
    return sorted(np.argsort(-key, kind="stable")[:n].tolist())


def build(spec):
    """spec: {"mlp": {part: {"total": n, "layers": [...], "floor": n} | {"<layer>": [kept]}},
              "drop_layers": {...}, "components": n | list, "mog_rank": [...], "kv": .., "q": .., "heads": ..}"""
    cuts = {}
    if spec.get("drop_layers"):
        cuts["drop_layers"] = spec["drop_layers"]
    mlp, bias = {}, {}
    for part, s in spec.get("mlp", {}).items():
        dropped = set(spec.get("drop_layers", {}).get(part, []))
        if "total" in s or "frac" in s:
            layers = [i for i in (s.get("layers") or range(NL[part])) if i not in dropped]
            total = s["total"] if "total" in s else int(round(s["frac"] * NU[part] * len(layers)))
            sel = select(part, total, layers, s.get("floor", 0), s.get("per_layer", False))
        else:
            sel = {int(k): v for k, v in s.items()}
        for i, kept in sel.items():
            if len(kept) == NU[part]:
                continue
            mlp[f"{part}.{i}"] = kept
            if spec.get("comp", True):
                bias[f"{part}.{i}"] = [float(x) for x in comp(part, i, kept)]
    if mlp:
        cuts["mlp"] = mlp
    if bias:
        cuts["bias_add"] = bias
    if "components" in spec:
        c = spec["components"]
        cuts["mog_components"] = components(c, spec.get("comp_mode", "fa")) if isinstance(c, int) else c
    for k in ("mog_rank", "kv", "q", "heads", "phone_rows", "lang_rows"):
        if k in spec:
            cuts[k] = spec[k]
    return cuts


def write(name, spec):
    cuts = build(spec)
    p = WS / "exp" / f"{name}.json"
    p.write_text(json.dumps(cuts))
    (WS / "exp" / f"{name}.spec.json").write_text(json.dumps(spec))
    info = {k: len(v) for k, v in cuts.get("mlp", {}).items()}
    print(name, "mlp kept:", info, "components:", len(cuts.get("mog_components", [])) or "all")
    return cuts


if __name__ == "__main__":
    import sys
    write(sys.argv[1], json.loads(sys.argv[2]))
