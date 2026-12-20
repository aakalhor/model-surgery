import numpy as np, time
from lab import *
L = Lab()
syms = "khfsʃθptbdvzɡʒðɹɾlʔnmwɔəɑoʊuæɛi"
r = {s: L.row(s) for s in syms}
def cb(_ix, **w): return sum(c * r[s][_ix] for s, c in w.items())
T = {"h": dict(h=1), "kh.5": dict(k=.5, h=.5), ".7h.3ʃ": dict(h=.7, ʃ=.3), "h+k-ɡ": dict(h=1, k=1, ɡ=-1),
     "h+.5(ɔ-ə)": dict(h=1, ɔ=.5, ə=-.5), ".6h.4ɹ": dict(h=.6, ɹ=.4), ".7h.3w": dict(h=.7, w=.3),
     ".5h.3k.2ɹ": dict(h=.5, k=.3, ɹ=.2), "1.4h": dict(h=1.4), "h+.5(k-t)": dict(h=1, k=.5, t=-.5), "h+.5(ʃ-s)": dict(h=1, ʃ=.5, s=-.5)}
B = {"h": dict(h=1), "k": dict(k=1), "ʃ": dict(ʃ=1), "kh.5": dict(k=.5, h=.5)}
ctxs = ["bˈɑːXɑː", "dˈiXi", "mˈæXt", "Xˈɔd", "tˈɑːɾiXi"]
t0 = time.time()
print(f"{'T':12s} {'B':5s} | per ctx: unvoiced ms / dB / %0.8-2.5k / %2.5-5k / min dB")
for tn, tw in T.items():
    for bn, bw in B.items():
        L.set("x", cb(0, **bw), cb(1, **tw))
        out = []
        for ctx in ctxs:
            toks = [("x" if c == "X" else c) for c in ctx]
            a, d, f0, n = synth_full(L, toks); i = toks.index("x")
            F = frames_of(a, d, i, margin=1); un = F[:, 1] < 0.45; U = F[un] if un.any() else F[:1] * np.nan
            out.append(f"{un.sum()*6.25:3.0f}/{U[:,0].mean():4.0f}/{100*U[:,3].mean():3.0f}/{100*U[:,4].mean():3.0f}/{U[:,0].min():4.0f}")
        print(f"{tn:12s} {bn:5s} | " + "  ".join(out))
print(time.time() - t0)
