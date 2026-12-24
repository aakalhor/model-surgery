"""Writes cuts.json: one apply_cuts dictionary per target fraction (see NOTES.md for why each was chosen).
Selection uses only stats/practice_fa.npz and the weights; bias_add is the allowed mlp_mean formula."""
import json, sys
import combo2 as k, budget, cutbuild as c

A, B, C = k.A, k.B, k.C
CONFIGS = {
    # palette 128 comps / rank 16, phone MLPs 85 %, temp MLPs 82 %
    "0.75": dict(parts=[("phone_former", 0.85, None), ("temp_former", 0.82, None)],
                 comps=128, rank=16, mimi_heads=None),
    # extra size: palette 32 / rank 4, phone MLPs 80 %, temp MLPs 70 %  (= experiment e42)
    "0.7": dict(parts=[("phone_former", 0.80, None), ("temp_former", 0.70, None)],
                comps=32, rank=4, mimi_heads=None),
    # palette 32 / rank 4, phone 45 %, temp 45 %, mimi MLP 12.5 % + 4 of 8 heads,
    # trunk.0 30 %, trunk.1 75 %, dep.1 60 %
    "0.5": dict(parts=[("phone_former", 0.45, None), ("temp_former", 0.45, None), ("mimi_tr", 0.125, None),
                       ("mog.trunk", 0.30, [0]), ("mog.trunk", 0.75, [1]), ("dep_former", 0.6, [1])],
                comps=32, rank=4, mimi_heads=4),
    "0.33": dict(parts=[("phone_former", 0.20, None), ("temp_former", 0.25, None), ("mimi_tr", 0.125, None),
                        ("mog.trunk", 0.08, [0]), ("mog.trunk", 0.2, [1, 2]), ("dep_former", 0.22, None)],
                 comps=32, rank=4, mimi_heads=2),
    "0.25": dict(parts=[("phone_former", 0.08, None), ("temp_former", 0.105, None), ("mimi_tr", 0.06, None),
                        ("mog.trunk", 0.03, [0]), ("mog.trunk", 0.06, [1, 2]), ("dep_former", 0.08, None)],
                 comps=32, rank=4, mimi_heads=1),
}

if __name__ == "__main__":
    out = {"fractions": {}, "about": "see NOTES.md; built by final.py"}
    for f, cfg in CONFIGS.items():
        cuts = k.from_sel(cfg["parts"], comps=cfg["comps"], rank=cfg["rank"], mimi_heads=cfg["mimi_heads"])
        n = budget.count(cuts)
        lim = int((float(f) + 0.01) * budget.FULL)
        print(f, f"{n:,}", round(n / budget.FULL, 4), "limit", f"{lim:,}", "OK" if n <= lim else "TOO BIG")
        out["fractions"][f] = cuts
    json.dump(out, open(c.WS / "cuts.json", "w"))
