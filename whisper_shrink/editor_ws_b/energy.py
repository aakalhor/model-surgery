"""Removed 'relative energy' of a cuts file per family: sum over removed heads/units of (write norm / stream norm)^2,
using the stats-based estimates (head out_norm; unit std x ||fc2 col||; stream.py).  Used to compare experiments."""
import json, sys, re, glob
import numpy as np, lib
f = lib.fa(); st = dict(np.load("stream.npz"))
def energy(cuts):
    E = {"enc_self": 0.0, "enc_ffn": 0.0, "dec_self": 0.0, "dec_cross": 0.0, "dec_ffn": 0.0}
    dl = cuts.get("drop_layers", {})
    for part in ("encoder", "decoder"):
        for i in range(32):
            s2 = st[f"{part}.{i}"] ** 2; dropped = i in dl.get(part, [])
            for kind in (["self"] if part == "encoder" else ["self", "cross"]):
                n2 = f[f"{part}.{i}.{kind}.head.out_norm"].astype(float) ** 2
                keep = [] if dropped else cuts.get("heads", {}).get(f"{part}.{i}.{kind}", range(20))
                E[f"{part[:3]}_{kind}"] += (n2.sum() - n2[list(keep)].sum()) / s2
            u2 = lib.unit_scores(part, i) ** 2
            keep = [] if dropped else cuts.get("ffn", {}).get(f"{part}.{i}", None)
            if keep is not None:
                E[f"{part[:3]}_ffn"] += (u2.sum() - u2[list(keep)].sum()) / s2
    return E
if __name__ == "__main__":
    for p in sorted(glob.glob("exp/e*.json")):
        try: line = [l for l in open(p[:-5] + ".log", encoding="utf-8", errors="replace") if l.startswith("CER")][0]
        except Exception: continue
        E = energy(json.load(open(p)))
        cer = re.search(r"CER ([\d.]+)%", line).group(1); fr = re.search(r"fraction ([\d.]+)", line).group(1)
        print(p[4:-5], f"CER {cer:>6} frac {fr}", " ".join(f"{k} {v:.3f}" for k, v in E.items()), f"| tot {sum(E.values()):.3f}")
