import numpy as np
from lab import *
L = Lab()
syms = "khfsʃθptbdvzɡʒðɹɾlʔnmwɔəɑoʊuæɛiʌɐ"
r = {s: L.row(s) for s in syms}
def cb(_ix, **w): return sum(c * r[s][_ix] for s, c in w.items())
T = {"ɑ": dict(ɑ=1), "ʌ": dict(ʌ=1), "ɔ": dict(ɔ=1), "ə": dict(ə=1), ".5ɑ.5h": dict(ɑ=.5, h=.5), "ɑ+h": dict(ɑ=1, h=1),
     "ʌ+h": dict(ʌ=1, h=1), "ʌ+2h": dict(ʌ=1, h=2), "ɔ+2h+(k-t)": dict(ɔ=1, h=2, k=1, t=-1), "ʌ+(h-ə)": dict(ʌ=1, h=1, ə=-1)}
ctxs = ["bˈɑːXɑː", "dˈiXi", "sˈæXt", "Xˈub"]
print("cols per ctx: dur / unvoiced ms / mean dB / centroid(100Hz) / %0.8-2.5k / min dB")
for bn in ["ʃ", "s", "h", "f", "k"]:
  for tn, tw in T.items():
    L.set("x", cb(0, **{bn: 1}), cb(1, **tw))
    out = []
    for ctx in ctxs:
        toks = [("x" if c == "X" else c) for c in ctx]
        a, d, f0, n = synth_full(L, toks); i = toks.index("x")
        F = frames_of(a, d, i, margin=0); un = F[:, 1] < 0.45; U = F[un] if un.any() else F[:1] * np.nan
        out.append(f"{d[i+1]}/{un.sum()*6.25:3.0f}/{U[:,0].mean():4.0f}/{U[:,2].mean()/100:3.0f}/{100*U[:,3].mean():3.0f}/{F[:,0].min():4.0f}")
    print(f"B={bn} T={tn:12s} | " + "  ".join(out))
