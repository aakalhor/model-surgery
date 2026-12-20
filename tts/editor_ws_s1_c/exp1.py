import numpy as np
from lab import *
L = Lab()
r = {s: L.row(s) for s in "khfsʃθptbdvzɡʒðɹɾlʔnm"}
def comb(**w):
    b = sum(c * r[s][0] for s, c in w.items()); t = sum(c * r[s][1] for s, c in w.items()); return b, t
cands = {
 "k": comb(k=1), "h": comb(h=1), "f": comb(f=1), "s": comb(s=1), "ʃ": comb(ʃ=1),
 "kh.5": comb(k=.5, h=.5),
 "k+f-p": comb(k=1, f=1, p=-1),
 "k+s-t": comb(k=1, s=1, t=-1),
 "k+θ-t": comb(k=1, θ=1, t=-1),
 "k+avgfric": comb(k=1, f=.25, p=-.25, s=.25, t=-.5, θ=.25, v=.125, b=-.125, z=.125, d=-.125),
 "h+.5(k-ʔ)": comb(h=1, k=.5, ʔ=-.5),
 ".6h+.4ʃ": comb(h=.6, ʃ=.4),
 ".5k+.25h+.25ʃ": comb(k=.5, h=.25, ʃ=.25),
 ".33k.33h.33f": comb(k=1/3, h=1/3, f=1/3),
}
for ctx in ["bˈɑːXɑː", "ˈiXi", "Xˈɑːn", "bˈɑːX"]:
    print("==", ctx)
    for name, (b, t) in cands.items():
        L.set("x", b, t)
        toks = [("x" if c == "X" else c) for c in ctx]
        a, d, f0, n = synth_full(L, toks, f"x_{list(cands).index(name)}_{['a','i','ini','fin'][['bˈɑːXɑː','ˈiXi','Xˈɑːn','bˈɑːX'].index(ctx)]}.wav")
        i = toks.index("x")
        print(f"{name:16s} dur={d[i+1]:2d}", describe(tokseg(a, d, i)))
