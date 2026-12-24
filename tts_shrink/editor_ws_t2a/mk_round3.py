"""Round 3 probes: how far the palette projection goes, and finer cuts of the sensitive parts."""
import json, numpy as np, mk
S = mk.save
order = np.argsort(-mk.FA["mog.component.count"], kind="stable").tolist()
S("r3_pal_128x16.json", mk.build(comps=order[:128], rank=list(range(16))))
S("r3_pal_32x8.json", mk.build(comps=order[:32], rank=list(range(8))))
S("r3_pal_8x4.json", mk.build(comps=order[:8], rank=list(range(4))))
S("r3_trunk75.json", mk.build(mlp_frac={"mog.trunk": 0.75}))
S("r3_dep75.json", mk.build(mlp_frac={"dep_former": 0.75}))
S("r3_temp50.json", mk.build(mlp_frac={"temp_former": 0.5}))
S("r3_temp_early33.json", mk.build(mlp_frac={f"temp_former.{i}": 0.33 for i in range(0, 6)}))
S("r3_temp_late33.json", mk.build(mlp_frac={f"temp_former.{i}": 0.33 for i in range(6, 12)}))
S("r3_phone14_25.json", mk.build(mlp_frac={f"phone_former.{i}": 0.25 for i in (1, 2, 3, 4)}))
S("r3_phone05_25.json", mk.build(mlp_frac={"phone_former.0": 0.25, "phone_former.5": 0.25}))
S("r3_mimi33.json", mk.build(mlp_frac={"mimi_tr": 0.33}))
