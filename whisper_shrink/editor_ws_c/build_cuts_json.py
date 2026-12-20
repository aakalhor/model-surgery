"""Writes cuts.json: one apply_cuts dictionary per supported fraction, built by make_cuts.build from the
hand-chosen recipes below.  Run:  python build_cuts_json.py"""
import json
from pathlib import Path
import make_cuts as M

MID = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
RECIPES = {
    # only cuts that were each free on their own (dead encoder units, weak heads, vocabulary)
    "0.75": {"ffn_enc": "dead:0.003", "heads_dcross": "abs:0.1", "heads_dself": "abs:0.1", "heads_enc": "abs:0.15"},
    # + lowest-variance decoder units, encoder heads below 0.2   (runs/p_combo1)
    "0.66": {"ffn_enc": "dead:0.003", "ffn_dec": "vshare:0.01", "score": "var", "heads_dcross": "abs:0.1",
             "heads_dself": "abs:0.1", "heads_enc": "abs:0.2"},
    # + four mid decoder layers with weak cross-attention   (runs/e60)
    "0.6": {"ffn_enc": "dead:0.003", "ffn_dec": "vshare:0.01", "score": "var", "heads_dcross": "abs:0.1",
            "heads_dself": "abs:0.1", "heads_enc": "abs:0.2", "drop_dec": [14, 15, 17, 18]},
    # + decoder layers 9 and 11-20 deleted   (runs/y6)
    "0.5": {"ffn_enc": "dead:0.01", "ffn_dec": "vshare:0.01", "score": "var", "heads_dcross": "abs:0.1",
            "heads_dself": "abs:0.1", "heads_enc": "abs:0.2", "drop_dec": [9] + MID},
    # below ~0.46 nothing we tried still transcribes; these two only meet the size   (runs/a33, runs/f25)
    "0.33": {"ffn_enc": "vshare:0.05", "ffn_dec": "vshare:0.2", "score": "var", "heads_dcross": "abs:0.15",
             "heads_dself": "abs:0.15", "heads_enc": "abs:0.2", "drop_dec": MID},
    "0.25": {"ffn_enc": "vshare:0.1", "ffn_dec": "vshare:0.2", "score": "var", "heads_dcross": "abs:0.15",
             "heads_dself": "abs:0.15", "heads_enc": "abs:0.3", "drop_dec": [9] + MID + [28]},
}

if __name__ == "__main__":
    out = {}
    for k, r in RECIPES.items():
        out[k] = M.build(r)
        n = M.count(out[k])
        print(k, f"params {n:,} fraction {n / M.TOTAL:.4f}", "OK" if n <= (float(k) + 0.01) * M.TOTAL else "TOO BIG")
    Path(__file__).with_name("cuts.json").write_text(json.dumps(out))
