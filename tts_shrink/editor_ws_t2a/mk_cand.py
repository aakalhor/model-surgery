"""Candidate whole-model cuts for a fraction, written to cand_<name>.json (cuts.json is not touched).
usage: python mk_cand.py   (edit CANDS)"""
import json, sys
sys.path.insert(0, "tools")
import cutlib, build_v1_stats_only as bf
CANDS = {
    # 0.50 rebalanced after round 1: phone_former units count 4x, dep_former and trunk 2x, palette 253 comps
    "0.50_w1": dict(min_count=5, floor=0.08, drop={}, rank=None, weight={"phone_former": 4.0, "dep_former": 2.0, "mog.trunk": 2.0}),
}
if __name__ == "__main__":
    state, config = cutlib.load_full()
    out, rep = bf.make(state, config, CANDS)
    for k in out:
        json.dump(out[k], open(f"cand_{k}.json", "w"))
        print(k, rep[k]["params"], rep[k]["fraction"], rep[k]["components"]); print(" keep", rep[k]["keep_frac"])
