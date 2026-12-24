"""Check: my compensation equals cutlib.compensation; count parameters of a cuts file (no model run)."""
import sys, json, time, numpy as np
sys.path.insert(0, "tools")
import cutlib, mk
t = time.time()
state, config = cutlib.load_full()
print("load", time.time() - t, "params", cutlib.count_params(state), next(iter(state.values())).dtype)
if len(sys.argv) > 1 and sys.argv[1] == "verify":
    for part, i in (("temp_former", 3), ("mimi_tr", 2), ("mog.trunk", 1)):
        kept = mk.keep_units(part, i, 0.5)
        n = len(mk.FA[f"{part}.{i}.mlp.mean_act"]); removed = sorted(set(range(n)) - set(kept))
        a = np.asarray(cutlib.compensation(state, mk.FA, f"{part}.{i}", removed), dtype=np.float32); b = mk.comp(part, i, kept)
        print(part, i, "max abs diff", np.abs(a - b).max(), "norm", np.linalg.norm(a))
for fn in sys.argv[1:]:
    if fn == "verify": continue
    s2, c2 = cutlib.apply_cuts(state, config, json.load(open(fn)))
    n = cutlib.count_params(s2); print(fn, n, round(n / mk.TOTAL, 4))
