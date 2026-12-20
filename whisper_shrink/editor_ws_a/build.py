"""Build apply_cuts-format files from a compact spec. Analysis-side tool (reads stats/ and model/);
shrink.py itself only reads the final cuts.json.

spec = {
  "vocab": true,                              # use vocab_keep.json
  "drop": {"encoder": [...], "decoder": [...]},
  "ffn": {"encoder": f | {layer: f}, "decoder": ...},   # fraction (<=1) or count (>1) of units kept, by score
  "heads": {"encoder.self": rule, "decoder.self": rule, "decoder.cross": rule}
           rule = {"rel": r}   keep heads with out_norm >= r * (layer max)
                | {"n": k}     keep top-k per layer
                | {"abs": a}   keep heads with out_norm >= a
                | per-layer dict {"0": rule, ..., "default": rule}
}
"""
import json, sys
from pathlib import Path
import numpy as np
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
FA = np.load(HERE / "stats" / "fa_practice.npz")
D, H, HD, F, V, L = 1280, 20, 64, 5120, 51866, 32
_cn = None

def colnorm(part, i):
    global _cn
    if _cn is None:
        _cn = dict(np.load(HERE / "colnorms.npz"))
    return _cn[f"{part}.{i}.colnorm"]

def unit_score(part, i, kind="fire"):
    ma, mm, fr = (FA[f"{part}.{i}.ffn.{k}"].astype(np.float64) for k in ("mean_abs", "mean_act", "fire_rate"))
    cn = colnorm(part, i).astype(np.float64)
    if kind == "fire":      # mean |output| weighted up for units that actually switch on
        return cn * ma * (0.2 + fr)
    if kind == "fire2":
        # Encoder stats are inconsistent: mean_act is averaged over a different frame set (all 1500 frames,
        # mostly padding) than mean_abs / fire_rate (which can be smaller than |mean_act|). A unit whose
        # all-frame mean differs from its speech-frame level is (a) frame-type dependent, i.e. not constant,
        # and (b) badly served by the ffn_mean constant. Add that gap to the score.
        est = ma * np.clip(4 * fr - 1, -1, 1)          # rough speech-frame mean: -ma if silent, +ma if firing
        return cn * (ma * (0.2 + fr) + np.abs(mm - est))
    if kind == "abs":
        return cn * ma
    if kind == "pos":       # E[max(a,0)]
        return cn * np.maximum(ma + mm, 0) / 2
    raise ValueError(kind)

def kept_units(part, i, f, kind="fire"):
    n = int(round(f * F)) if f <= 1 else int(f)
    s = unit_score(part, i, kind)
    order = np.lexsort((np.arange(F), -s))      # deterministic: score desc, index asc
    return sorted(int(j) for j in order[:n])

def comp_vector(part, i, kept, f):
    """ffn_mean: fc2.weight[:, removed] @ mean_act[removed] (same arithmetic as tools/activity.py comp)"""
    w = f.get_tensor(f"model.{part}.layers.{i}.fc2.weight").float().numpy()
    m = FA[f"{part}.{i}.ffn.mean_act"].astype(np.float64)
    removed = np.array(sorted(set(range(F)) - set(kept)), dtype=np.int64)
    return (w[:, removed].astype(np.float64) @ m[removed]).astype(np.float32)

_RES = None
def dec_resid():
    """Rough residual-stream norm entering each decoder layer: start from token+position embedding (~0.75)
    and add, in quadrature, every head's mean output norm and the FFN's active part."""
    global _RES
    if _RES is None:
        r2, out = 0.75 ** 2, []
        for i in range(L):
            out.append(float(np.sqrt(r2)))
            s = FA[f"decoder.{i}.self.head.out_norm"].astype(np.float64)
            c = FA[f"decoder.{i}.cross.head.out_norm"].astype(np.float64)
            r2 += (s ** 2).sum() + (c ** 2).sum() + (unit_score("decoder", i, "pos") ** 2).sum()
        _RES = out
    return _RES

def head_rule(part, kind, i, rule):
    if rule is None:
        return list(range(H))
    if "default" in rule or any(k.isdigit() for k in rule):
        rule = rule.get(str(i), rule.get("default"))
        if rule is None:
            return list(range(H))
    n = FA[f"{part}.{i}.{kind}.head.out_norm"].astype(np.float64)
    order = np.lexsort((np.arange(H), -n))
    if "n" in rule:
        keep = order[: rule["n"]]
    elif "rel" in rule:
        keep = [h for h in range(H) if n[h] >= rule["rel"] * n.max()]
        if "min" in rule and len(keep) < rule["min"]:
            keep = order[: rule["min"]]
    elif "abs" in rule:
        keep = [h for h in range(H) if n[h] >= rule["abs"]]
    elif "relres" in rule:   # decoder only: out_norm relative to the estimated residual-stream norm at that layer
        keep = [h for h in range(H) if n[h] >= rule["relres"] * dec_resid()[i]]
        if len(keep) < rule.get("min", 0):
            keep = order[: rule["min"]]
    elif "mass" in rule:     # smallest top-k set holding this share of sum(out_norm^2)
        c = np.cumsum(n[order] ** 2) / np.sum(n ** 2)
        keep = order[: int(np.searchsorted(c, rule["mass"])) + 1]
    else:
        raise ValueError(rule)
    return sorted(int(h) for h in keep)

def build(spec):
    cuts = {"drop_layers": {"encoder": [], "decoder": []}, "heads": {}, "ffn": {}, "bias_add": {}}
    drop = spec.get("drop", {})
    cuts["drop_layers"] = {p: sorted(drop.get(p, [])) for p in ("encoder", "decoder")}
    if spec.get("vocab"):
        cuts["vocab"] = json.loads((HERE / "vocab_keep.json").read_text())["ids_nolatin" if spec["vocab"] == "nolatin" else "ids"]
    kind = spec.get("score", "fire")
    # "gut": {"encoder": [...], "decoder": [...]}  soft layer drop: no heads, no FFN units, FFN replaced by its
    # ffn_mean constant (keeps only biases + layer norms, ~9k params)
    gut = spec.get("gut", {})
    with safe_open(str(HERE / "model" / "model.safetensors"), framework="pt") as f:
        for part in ("encoder", "decoder"):
            fs = spec.get("ffn", {}).get(part)
            if isinstance(fs, dict) and "tau" in fs:
                fs = {"default": fs}
            if fs is None:
                fs = 1.0
            for i in range(L):
                if i in cuts["drop_layers"][part]:
                    continue
                if i in gut.get(part, []):
                    cuts["ffn"][f"{part}.{i}"] = []
                    cuts["bias_add"][f"{part}.{i}.fc2"] = [float(x) for x in comp_vector(part, i, [], f)]
                    for kd in (("self",) if part == "encoder" else ("self", "cross")):
                        cuts["heads"][f"{part}.{i}.{kd}"] = []
                    continue
                fr = fs.get(str(i), fs.get("default", 1.0)) if isinstance(fs, dict) else fs
                if isinstance(fr, dict) and "dead" in fr:   # remove only units that are silent on Farsi
                    ma = FA[f"{part}.{i}.ffn.mean_abs"]; mm = FA[f"{part}.{i}.ffn.mean_act"]
                    kept = [int(j) for j in np.nonzero((ma >= fr["dead"]) | (np.abs(mm) >= fr["dead"]))[0]]
                    cuts["ffn"][f"{part}.{i}"] = kept
                    cuts["bias_add"][f"{part}.{i}.fc2"] = [float(x) for x in comp_vector(part, i, kept, f)]
                    fr = None
                if isinstance(fr, dict):      # {"tau": t, "score": kind}: smallest top set holding share t of the score mass
                    sc = np.sort(unit_score(part, i, fr.get("score", kind)))[::-1]
                    fr = max(int(np.searchsorted(np.cumsum(sc) / sc.sum(), fr["tau"])) + 1, 2)
                if fr is not None and fr != 1.0 and fr != F:
                    fsd = fs.get(str(i), fs.get("default")) if isinstance(fs, dict) else None
                    kept = kept_units(part, i, fr, fsd.get("score", kind) if isinstance(fsd, dict) else kind)
                    cuts["ffn"][f"{part}.{i}"] = kept
                    cuts["bias_add"][f"{part}.{i}.fc2"] = [float(x) for x in comp_vector(part, i, kept, f)]
                for kd in (("self",) if part == "encoder" else ("self", "cross")):
                    rule = spec.get("heads", {}).get(f"{part}.{kd}")
                    if rule is not None:
                        hk = head_rule(part, kd, i, rule)
                        if len(hk) < H:
                            cuts["heads"][f"{part}.{i}.{kd}"] = hk
    return cuts

def count(cuts):
    """analytic parameter count of the cut model"""
    nv = len(cuts["vocab"]) if "vocab" in cuts else V
    total = nv * D + 1500 * D + 448 * D            # tied table, encoder pos, decoder pos
    total += (128 * D * 3 + D) + (D * D * 3 + D)    # conv1, conv2
    total += 2 * D * 2                              # final layer norms
    det = {}
    for part in ("encoder", "decoder"):
        sub = 0
        for i in range(L):
            if i in cuts["drop_layers"].get(part, []):
                continue
            n = len(cuts["ffn"].get(f"{part}.{i}", range(F)))
            p = n * D + n + D * n + D + 2 * D       # fc1, fc2, final_layer_norm
            for kd in (("self",) if part == "encoder" else ("self", "cross")):
                d = HD * len(cuts["heads"].get(f"{part}.{i}.{kd}", range(H)))
                p += 3 * d * D + 2 * d + d * D + D + 2 * D   # q,k,v (+q,v bias), out, layer norm
            sub += p
        det[part] = sub
        total += sub
    return total, det

FULL = None
def frac(cuts):
    global FULL
    if FULL is None:
        FULL = count({"drop_layers": {}, "heads": {}, "ffn": {}})[0]
    t, det = count(cuts)
    return t / FULL, t, det

if __name__ == "__main__":
    name = sys.argv[1]
    spec = json.loads(sys.argv[2])
    cuts = build(spec)
    fr, t, det = frac(cuts)
    (HERE / "exp" / f"{name}.json").write_text(json.dumps(cuts))
    (HERE / "exp" / f"{name}.spec.json").write_text(json.dumps(spec))
    nh = sum(H - len(v) for v in cuts["heads"].values())
    print(f"{name}: params {t:,} fraction {fr:.4f} enc {det['encoder']:,} dec {det['decoder']:,} heads removed {nh}")
