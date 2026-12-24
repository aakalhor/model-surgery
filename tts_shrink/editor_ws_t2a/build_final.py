"""Builds the delivered cuts.json: one apply_cuts dict per fraction, from the specs chosen after measurement.
Every bias_add is recomputed here with cutlib.compensation (the listed mlp_mean formula)."""
import json, sys
import numpy as np
sys.path.insert(0, "tools")
import cutlib, mk, specs, fit

# fraction key -> (spec name, fit temp_former to this fraction or None, floor)
FINAL = {
    "0.75": ("A75", None, None),
    "0.65": ("K", 0.64, 0.10),
    "0.60": ("K", 0.59, 0.10),
    "0.50": ("M50", 0.50, 0.10),
    "0.33": ("R33a", 0.33, 0.05),
    "0.25": ("R25a", 0.25, 0.02),
}


def main():
    state, config = cutlib.load_full()
    out, rep = {}, {}
    for key, (name, fr, floor) in FINAL.items():
        sp = specs.SPECS[name]
        if fr is not None:
            sp = fit.fit(state, config, sp, fr, floor)
        cuts = specs.cuts_of(sp)
        for layer, kept in cuts.get("mlp", {}).items():
            n = len(mk.SC[layer]); removed = sorted(set(range(n)) - set(kept))
            v = np.asarray(cutlib.compensation(state, mk.FA, layer, removed), dtype=np.float32)
            cuts["bias_add"][layer] = [float(x) for x in v]
        s2, _ = cutlib.apply_cuts(state, config, cuts); n2 = cutlib.count_params(s2); del s2
        assert n2 <= (float(key) + 0.01) * mk.TOTAL, (key, n2)
        out[key] = cuts
        rep[key] = dict(spec=name, params=n2, fraction=round(n2 / mk.TOTAL, 4),
                        components=len(cuts.get("mog_components", [])), rank=len(cuts.get("mog_rank", [])),
                        drop_layers=cuts.get("drop_layers", {}),
                        keep_frac={k: round(len(v) / len(mk.SC[k]), 3) for k, v in sorted(cuts.get("mlp", {}).items())},
                        temp_fit=sp.get("greedy"))
        print(key, name, n2, round(n2 / mk.TOTAL, 4), flush=True)
    json.dump(out, open("cuts.json", "w"))
    json.dump(rep, open("final_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
