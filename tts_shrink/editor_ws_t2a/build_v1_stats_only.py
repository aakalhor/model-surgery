"""Builds cuts.json (one apply_cuts dict per target fraction) from the precomputed statistics only.
NO measure.py result went into this file: the harness refused to run (disk guard), see NOTES.md.

Allocation rule (my judgement, no fitting):
  * palette components: keep those the full model picked at least `min_count` times on Farsi practice;
  * MLP units: in each layer a unit's importance is share_j = (std_j*||W_down[:,j]||)^2 / sum over the layer,
    i.e. the share of that MLP's output variance lost if the unit is replaced by its mean (mlp_mean
    compensation).  Units are removed globally in increasing share-per-parameter order until the size target
    is met, never going below `floor` of a layer's units;
  * deeper targets additionally drop whole layers / rank dimensions listed in PLAN (blind choices).
bias_add vectors come from cutlib.compensation (the listed formula) so they match the scorer's audit."""
import json, sys
import numpy as np
sys.path.insert(0, "tools")
import cutlib, mk

TOTAL = mk.TOTAL
PLAN = {
    "0.75": dict(min_count=1, floor=0.25, drop={}, rank=None),
    "0.50": dict(min_count=2, floor=0.10, drop={}, rank=None),
    "0.33": dict(min_count=4, floor=0.04, drop={}, rank=None),
    "0.25": dict(min_count=10, floor=0.02, drop={"mimi_tr": [2], "mog.trunk": [1]}, rank=None),
}
UNIT_COST = {"phone_former": 3072, "temp_former": 3072, "dep_former": 3072, "mog.trunk": 3072, "mimi_tr": 1024}


def allocate(need, floor, drop, weight=None):
    """Return {layer: kept units} removing at least `need` parameters of MLP units."""
    cand = []
    for part, n in mk.NL.items():
        for i in range(n):
            if i in drop.get(part, []):
                continue
            s = mk.SC[f"{part}.{i}"].astype(np.float64) ** 2
            share = s / s.sum()
            order = np.argsort(share, kind="stable")
            nfloor = int(np.ceil(len(s) * floor))
            for j in order[: len(s) - nfloor]:
                cand.append((share[j] * (weight or {}).get(part, 1.0) / UNIT_COST[part], part, i, int(j)))
    cand.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    removed, got = {}, 0
    for sh, part, i, j in cand:
        if got >= need:
            break
        removed.setdefault((part, i), set()).add(j)
        got += UNIT_COST[part]
    kept = {}
    for (part, i), r in removed.items():
        n = len(mk.SC[f"{part}.{i}"])
        kept[f"{part}.{i}"] = sorted(set(range(n)) - r)
    return kept


def make(state, config, plans):
    out, report = {}, {}
    for key, p in plans.items():
        target = int((float(key[:4]) + 0.01) * TOTAL) - 200_000   # small safety margin under the limit
        base = {"mog_components": mk.top_components(min_count=p["min_count"])}
        if p["drop"]:
            base["drop_layers"] = p["drop"]
        if p["rank"]:
            base["mog_rank"] = p["rank"]
        s1, _ = cutlib.apply_cuts(state, config, base)
        n1 = cutlib.count_params(s1); del s1
        kept = allocate(n1 - target, p["floor"], p["drop"], p.get("weight"))
        cuts = dict(base); cuts["mlp"] = kept; cuts["bias_add"] = {}
        for name, k in kept.items():
            n = len(mk.SC[name]); removed = sorted(set(range(n)) - set(k))
            v = np.asarray(cutlib.compensation(state, mk.FA, name, removed), dtype=np.float32)
            cuts["bias_add"][name] = [float(x) for x in v]
        s2, _ = cutlib.apply_cuts(state, config, cuts)
        n2 = cutlib.count_params(s2); del s2
        out[key] = cuts
        report[key] = dict(params=n2, fraction=round(n2 / TOTAL, 4), components=len(base["mog_components"]),
                           keep_frac={k: round(len(v) / len(mk.SC[k]), 3) for k, v in sorted(kept.items())},
                           var_share_lost={k: round(float(1 - (mk.SC[k][v] ** 2).sum() / (mk.SC[k] ** 2).sum()), 3) for k, v in sorted(kept.items())})
        print(key, n2, n2 / TOTAL, "limit", (float(key[:4]) + 0.01) * TOTAL, flush=True)
    return out, report


def main():
    state, config = cutlib.load_full()
    out, report = make(state, config, PLAN)
    json.dump(out, open("cuts_v1_stats_only.json", "w"))
    json.dump(report, open("v1_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
