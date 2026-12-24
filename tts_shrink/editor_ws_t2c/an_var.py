"""For every measured experiment: the share of each layer's MLP output variance that the cut removed
(v = removed sum of score^2 / total), next to the measured CER / similarity. Used to calibrate how much
variance each part tolerates."""
import json, glob, re, numpy as np, cutbuild as c
def vremoved(cuts):
    out={}
    for k,kept in cuts.get("mlp",{}).items():
        part,i=k.rsplit(".",1); s2=c.score(part,int(i))**2
        out[k]=1-s2[kept].sum()/s2.sum()
    return out
if __name__=="__main__":
    for f in sorted(glob.glob("exp/e*.json")):
        if f.endswith("spec.json"): continue
        n=f[4:-5]; cuts=json.load(open(f)); v=vremoved(cuts)
        try: r=[l for l in open(f"logs/{n}.log",encoding="utf-8",errors="ignore") if l.startswith("CER")][0]
        except Exception: continue
        m=re.search(r"CER ([\d.]+)%\s+speaker similarity ([\d.]+)\s+params ([\d,]+)\s+fraction ([\d.]+)",r)
        print(f"{n:22s} CER {m.group(1):>6s} sim {m.group(2)} frac {m.group(4)}  v: "+" ".join(f"{k.replace('_former','').replace('mog.','')}:{x:.3f}" for k,x in v.items()))
