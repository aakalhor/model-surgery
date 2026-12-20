import numpy as np
from lab import *
L = Lab()
syms = "khfsʃθptbdvzɡʒðɹɾlʔnmwɔəɑoʊuæɛi"
r = {s: L.row(s) for s in syms}
def cb(_ix, **w): return sum(c * r[s][_ix] for s, c in w.items())
T = {"h": dict(h=1), "1.5h": dict(h=1.5), "2h": dict(h=2), "3h": dict(h=3),
     "h+(ʃ-s)": dict(h=1, ʃ=1, s=-1), "h+2(ʃ-s)": dict(h=1, ʃ=2, s=-2),
     "h+(k-t)": dict(h=1, k=1, t=-1), "h+1.5(k-t)": dict(h=1, k=1.5, t=-1.5),
     "ʃ+(k-t)": dict(ʃ=1, k=1, t=-1), "ʃ+(h-s)": dict(ʃ=1, h=1, s=-1),
     ".5ʃ.5h+(k-t)": dict(ʃ=.5, h=.5, k=1, t=-1),
     ".6h.4ɑ": dict(h=.6, ɑ=.4), ".6h.4ɔ": dict(h=.6, ɔ=.4), ".6h.4w": dict(h=.6, w=.4), "h+.5w": dict(h=1, w=.5),
     "ʃ+(w-j)?": dict(ʃ=1, w=.5), "ʃ+(ɡ-d)": dict(ʃ=1, ɡ=1, d=-1), "s+(k-t)+(h-s)": dict(k=1, t=-1, h=1),
     "f+(k-p)": dict(f=1, k=1, p=-1), "θ+(k-t)": dict(θ=1, k=1, t=-1), "2h+(k-t)": dict(h=2, k=1, t=-1),
     ".5h.5f": dict(h=.5, f=.5), "h+f": dict(h=1, f=1), "h+ʃ": dict(h=1, ʃ=1), "h+θ": dict(h=1, θ=1),
     "h+f+(k-p)": dict(h=1, f=1, k=1, p=-1)}
ctxs = ["bˈɑːXɑː", "dˈiXi", "sˈæXt", "Xˈub"]
print("cols per ctx: unvoiced ms / mean dB / centroid(100Hz) / %<2.5k (0.8-2.5) / min dB")
for bn in ["h", "ʃ"]:
  for tn, tw in T.items():
    L.set("x", cb(0, **{bn: 1}), cb(1, **tw))
    out = []
    for ctx in ctxs:
        toks = [("x" if c == "X" else c) for c in ctx]
        a, d, f0, n = synth_full(L, toks); i = toks.index("x")
        F = frames_of(a, d, i, margin=1); un = F[:, 1] < 0.45; U = F[un] if un.any() else F[:1] * np.nan
        out.append(f"{un.sum()*6.25:3.0f}/{U[:,0].mean():4.0f}/{U[:,2].mean()/100:3.0f}/{100*U[:,3].mean():3.0f}/{U[:,0].min():4.0f}")
    print(f"B={bn} T={tn:14s} | " + "  ".join(out))
