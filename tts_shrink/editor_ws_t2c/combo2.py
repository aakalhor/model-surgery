"""Configurations built with the global-share selection (cutbuild.select), which measured better than
equal-variance targets: parts = [(part, keep_fraction, layers or None), ...]."""
import json, cutbuild as c, combo, budget


def from_sel(parts, comps=32, rank=4, mimi_heads=4):
    cuts = {"mog_components": c.components(comps), "mog_rank": list(range(rank)), "mlp": {}, "bias_add": {}}
    for part, frac, layers in parts:
        layers = list(range(c.NL[part])) if layers is None else layers
        sel = c.select(part, int(round(frac * c.NU[part] * len(layers))), layers)
        for i, kept in sel.items():
            if len(kept) == c.NU[part]:
                continue
            cuts["mlp"][f"{part}.{i}"] = kept
            cuts["bias_add"][f"{part}.{i}"] = [float(x) for x in c.comp(part, i, kept)]
    if mimi_heads:
        cuts["heads"] = {f"mimi_tr.{i}": combo.top_heads("mimi_tr", i, mimi_heads) for i in range(8)}
    return cuts


A, B, C = [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]
