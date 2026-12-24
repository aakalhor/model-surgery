"""Whole-model cut specifications tried in round 4+ (each one is a judgement call informed by the probes).
A spec: comps (n top components by Farsi pick count), rank (n first rank dims; all 64 are equivalent),
drop (layers), mlp (keep fraction per part or per layer; units ranked by std*||W_down col||)."""
import json, sys, numpy as np, mk

def L(part, idx, f):
    return {f"{part}.{i}": f for i in idx}

SPECS = {
    # 0.75: only things that were free one at a time
    "A75": dict(comps=128, rank=16, drop={"mimi_tr": [2, 3]},
                mlp={**L("phone_former", (1, 2, 3, 4), 0.5), **L("temp_former", (0, 1, 2), 0.75)}),
    # ~0.60
    "B60": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3], "mog.trunk": [1]},
                mlp={**L("phone_former", (1, 2, 3, 4), 0.5), **L("temp_former", range(0, 6), 0.33),
                     **L("temp_former", range(6, 12), 0.85)}),
    # 0.50 first try: every lever at the depth that was free alone, temp late layers lightly
    "C50": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3], "mog.trunk": [1]},
                mlp={"phone_former": 0.25, **L("temp_former", range(0, 6), 0.33),
                     **L("temp_former", range(6, 12), 0.70), "dep_former": 0.75, "mimi_tr": 0.5}),
    # round 5: P = everything that was free alone; X1 = P + early temp + trunk layer drop
    "P": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3]}, mlp={"phone_former": 0.25, "mimi_tr": 0.5}),
    "X1": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3], "mog.trunk": [1]},
               mlp={"phone_former": 0.25, "mimi_tr": 0.5, **L("temp_former", range(0, 6), 0.33)}),
    "T_early20": dict(mlp=L("temp_former", range(0, 6), 0.20)),
    # round 6: 0.50 with temp_former cut by the variance-greedy allocation of the first (stats-only) 0.50
    # file ("v1temp": measured alone at CER 4.07 / sim 0.892), no dep cut
    "D50": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3]}, v1=("temp_former",),
                mlp={"phone_former": 0.25, "mimi_tr": 0.5, "mog.trunk": 0.94}),
    "E50": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3], "mog.trunk": [1]}, v1=("temp_former",),
                mlp={**L("phone_former", (1, 2, 3, 4), 0.25), **L("phone_former", (0, 5), 0.5), "mimi_tr": 0.5}),
    # round 7
    "G50": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3]}, v1=("temp_former",),
                mlp={**L("phone_former", (1, 2, 3, 4), 0.25), **L("phone_former", (0, 5), 0.5), "mimi_tr": 0.5, "mog.trunk": 0.78}),
    "H50": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3]}, v1=("temp_former",),
                mlp={**L("phone_former", (1, 2, 3, 4), 0.125), **L("phone_former", (0, 5), 0.5), "mimi_tr": 0.5, "mog.trunk": 0.94}),
    "T_e33_l50": dict(mlp={**L("temp_former", range(0, 6), 0.33), **L("temp_former", range(6, 12), 0.5)}),
    # deep sizes: temp_former keep fraction is fitted to the size limit by fit.py
    "R33a": dict(comps=8, rank=4, drop={"mimi_tr": [1, 2, 3, 4, 5, 6]},
                 mlp={**L("phone_former", (1, 2, 3, 4), 0.125), **L("phone_former", (0, 5), 0.25),
                      "mimi_tr": 0.5, "mog.trunk": 0.33, "dep_former": 0.33}),
    "R25a": dict(comps=8, rank=4, drop={"mimi_tr": [1, 2, 3, 4, 5, 6]},
                 mlp={**L("phone_former", (1, 2, 3, 4), 0.06), **L("phone_former", (0, 5), 0.125),
                      "mimi_tr": 0.25, "mog.trunk": 0.15, "dep_former": 0.15}),
    # edge search: best recipe (no trunk / dep cut), temp_former fitted to the size
    "K": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3]},
              mlp={**L("phone_former", (1, 2, 3, 4), 0.25), **L("phone_former", (0, 5), 0.5), "mimi_tr": 0.5}),
    # 0.33 alternative: give everything to the text path (phone + temp), sacrifice the voice parts
    "R33b": dict(comps=8, rank=4, drop={"mimi_tr": [1, 2, 3, 4, 5, 6]},
                 mlp={"phone_former": 0.25, "mimi_tr": 0.25, "mog.trunk": 0.10, "dep_former": 0.10}),
    "dropP2": dict(drop={"phone_former": [2]}),
    # 0.50 variant: more from the trunk (voice), less from temp_former (text)
    "M50": dict(comps=32, rank=8, drop={"mimi_tr": [2, 3]},
                mlp={**L("phone_former", (1, 2, 3, 4), 0.25), **L("phone_former", (0, 5), 0.5), "mimi_tr": 0.5, "mog.trunk": 0.60}),
}

def greedy_keep(part, avg, floor=0.05, layers=None):
    """Variance-greedy allocation inside one part: remove units in increasing order of their share of their
    own layer's score^2 until the part keeps `avg` of its units (same rule as the stats-only v1 file)."""
    layers = list(range(mk.NL[part])) if layers is None else list(layers)
    cand, n_tot = [], 0
    for i in layers:
        sq = mk.SC[f"{part}.{i}"].astype(np.float64) ** 2
        share = sq / sq.sum(); n = len(sq); n_tot += n
        order = np.argsort(share, kind="stable")
        for j in order[: n - int(np.ceil(n * floor))]:
            cand.append((share[j], i, int(j)))
    cand.sort()
    rem = {i: set() for i in layers}
    for sh, i, j in cand[: int(round(n_tot * (1 - avg)))]:
        rem[i].add(j)
    return {f"{part}.{i}": sorted(set(range(len(mk.SC[f"{part}.{i}"]))) - rem[i]) for i in layers}

V1 = None
def cuts_of(spec):
    global V1
    c = _cuts_of(spec)
    for part, (avg, floor) in (spec.get("greedy") or {}).items():
        for k, kept in greedy_keep(part, avg, floor).items():
            p, i = k.rsplit(".", 1)
            if int(i) in (spec.get("drop") or {}).get(p, []):
                continue
            c.setdefault("mlp", {})[k] = kept
            c.setdefault("bias_add", {})[k] = [float(x) for x in mk.comp(p, int(i), kept)]
    if spec.get("v1"):   # explicit kept-unit lists taken from the stats-only 0.50 allocation
        if V1 is None:
            V1 = json.load(open("cuts_v1_stats_only.json"))["0.50"]["mlp"]
        for k, kept in V1.items():
            if k.startswith(tuple(spec["v1"])):
                part, i = k.rsplit(".", 1)
                c.setdefault("mlp", {})[k] = kept
                c.setdefault("bias_add", {})[k] = [float(x) for x in mk.comp(part, int(i), kept)]
    return c

def _cuts_of(spec):
    order = np.argsort(-mk.FA["mog.component.count"], kind="stable").tolist()
    return mk.build(mlp_frac=spec.get("mlp"), drop=spec.get("drop"),
                    comps=order[:spec["comps"]] if spec.get("comps") else None,
                    rank=list(range(spec["rank"])) if spec.get("rank") else None)

if __name__ == "__main__":
    sys.path.insert(0, "tools")
    import cutlib
    state, config = cutlib.load_full()
    for name in sys.argv[1:]:
        c = cuts_of(SPECS[name]); mk.save(f"s_{name}.json", c)
        s2, _ = cutlib.apply_cuts(state, config, c); n = cutlib.count_params(s2); del s2
        print(name, n, round(n / mk.TOTAL, 4))
