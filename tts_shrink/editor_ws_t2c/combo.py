"""Builds a full configuration from per-layer variance targets.
keep_for_v(part, i, v): the smallest set of top-score units of that layer whose removal leaves at most a
share v of the layer's MLP output variance removed."""
import json, numpy as np, cutbuild as c, budget

FA = c.stats()


def keep_for_v(part, i, v):
    s2 = c.score(part, i) ** 2
    order = np.argsort(-s2)
    cs = np.cumsum(s2[order]) / s2.sum()
    n = int(np.searchsorted(cs, 1 - v) + 1) if v > 0 else len(s2)
    return sorted(order[:min(n, len(s2))].tolist())


def top_heads(part, i, n):
    e = FA[f"{part}.{i}.head.out_norm"] ** 2 + FA[f"{part}.{i}.head.out_norm_std"] ** 2
    return sorted(np.argsort(-e)[:n].tolist())


GROUPS = {"phone": [("phone_former", i) for i in range(6)],
          "tempA": [("temp_former", i) for i in range(0, 4)],
          "tempB": [("temp_former", i) for i in range(4, 8)],
          "tempC": [("temp_former", i) for i in range(8, 12)],
          "dep0": [("dep_former", 0)], "dep1": [("dep_former", 1)],
          "trunk0": [("mog.trunk", 0)], "trunk1": [("mog.trunk", 1)], "trunk2": [("mog.trunk", 2)],
          "mimi": [("mimi_tr", i) for i in range(8)]}


def make(v, comps=32, rank=4, mimi_heads=None, extra=None):
    """v: {group or 'part.layer': removed-variance target}."""
    cuts = {"mog_components": c.components(comps), "mog_rank": list(range(rank)), "mlp": {}, "bias_add": {}}
    per = {}
    for g, val in v.items():
        for part, i in GROUPS.get(g, [tuple([g.rsplit(".", 1)[0], int(g.rsplit(".", 1)[1])])] if g not in GROUPS else []):
            per[(part, i)] = val
    for (part, i), val in per.items():
        kept = keep_for_v(part, i, val)
        if len(kept) < c.NU[part]:
            cuts["mlp"][f"{part}.{i}"] = kept
            cuts["bias_add"][f"{part}.{i}"] = [float(x) for x in c.comp(part, i, kept)]
    if mimi_heads:
        cuts["heads"] = {f"mimi_tr.{i}": top_heads("mimi_tr", i, mimi_heads) for i in range(8)}
    if extra:
        cuts.update(extra)
    return cuts


def describe(cuts):
    n = budget.count(cuts)
    d = {}
    for k, kept in cuts["mlp"].items():
        d[k.replace("_former", "").replace("mog.", "")] = len(kept)
    return n, n / budget.FULL, d


def save(name, cuts):
    json.dump(cuts, open(c.WS / "exp" / f"{name}.json", "w"))
    n, f, d = describe(cuts)
    print(name, f"{n:,}", round(f, 4), d)
