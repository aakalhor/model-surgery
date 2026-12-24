"""Round 2 probes: levers not yet measured (palette size, rank, query heads, layer drops, phone split)."""
import json, numpy as np, mk
c = json.load(open("cuts.json"))["0.50"]
S = mk.save
S("r2_comps253.json", mk.build(comps=mk.top_components(min_count=5)))
S("r2_comps128.json", mk.build(comps=mk.top_components(min_count=10)))
S("r2_rank32.json", mk.build(rank=list(range(32))))
# phone split: only the two concentrated layers (0 and 5) at the 0.50 allocation / only layers 1-4 at 50%
S("r2_phone05.json", {"mlp": {k: c["mlp"][k] for k in ("phone_former.0", "phone_former.5")},
                      "bias_add": {k: c["bias_add"][k] for k in ("phone_former.0", "phone_former.5")}})
S("r2_phone14_50.json", mk.build(mlp_frac={f"phone_former.{i}": 0.5 for i in (1, 2, 3, 4)}))
# temp deeper: uniform 25% of units
S("r2_temp25.json", mk.build(mlp_frac={"temp_former": 0.25}))
# query heads: keep the 8 of 16 (temp) / 4 of 8 (phone, dep) with largest out_norm + out_norm_std
def qkeep(part, n, k):
    out = {}
    for i in range(n):
        s = mk.FA[f"{part}.{i}.head.out_norm"] + mk.FA[f"{part}.{i}.head.out_norm_std"]
        out[f"{part}.{i}"] = sorted(np.argsort(-s)[:k].tolist())
    return out
S("r2_q_temp8.json", {"q": qkeep("temp_former", 12, 8)})
S("r2_q_phone4.json", {"q": qkeep("phone_former", 6, 4)})
# layer drops
S("r2_drop_temp56.json", {"drop_layers": {"temp_former": [5, 6]}})
S("r2_drop_temp01.json", {"drop_layers": {"temp_former": [0, 1]}})
S("r2_drop_mimi23.json", {"drop_layers": {"mimi_tr": [2, 3]}})
S("r2_drop_trunk1.json", {"drop_layers": {"mog.trunk": [1]}})
# emptied MLPs (attention kept, MLP replaced by its mean) in the concentrated layers
S("r2_empty_p0_t0.json", mk.build(mlp_frac={"phone_former.0": 0.0, "temp_former.0": 0.0}))
