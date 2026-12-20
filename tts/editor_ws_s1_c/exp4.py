import numpy as np
from lab import *
L = Lab()
r = {s: L.row(s) for s in "khfsʃθptbdvzɡʒðɹɾlʔnm"}
def comb(**w):
    b = sum(c * r[s][0] for s, c in w.items()); t = sum(c * r[s][1] for s, c in w.items()); return b, t
cands = {
 "k": comb(k=1), "h": comb(h=1), "f": comb(f=1), "ʃ": comb(ʃ=1), "s": comb(s=1), "θ": comb(θ=1),
 "kh.5": comb(k=.5, h=.5), ".3k.7h": comb(k=.3, h=.7), ".7k.3h": comb(k=.7, h=.3),
 "k+f-p": comb(k=1, f=1, p=-1),
 "k+θ-t": comb(k=1, θ=1, t=-1),
 "k+s-t": comb(k=1, s=1, t=-1),
 "k+.5(f-p)": comb(k=1, f=.5, p=-.5),
 ".33k.33h.33f": comb(k=1/3, h=1/3, f=1/3),
 ".33k.33h.33ʃ": comb(k=1/3, h=1/3, ʃ=1/3),
 ".5h.5ʃ": comb(h=.5, ʃ=.5), ".7h.3ʃ": comb(h=.7, ʃ=.3),
 ".5k.5ʃ": comb(k=.5, ʃ=.5),
 "h+k-ɡ": comb(h=1, k=1, ɡ=-1),
 ".5h.5f": comb(h=.5, f=.5),
 ".4k.3h.15ʃ.15f": comb(k=.4, h=.3, ʃ=.15, f=.15),
}
for ctx in ["bˈɑːXɑː", "dˈiXi", "Xˈɑːn", "mˈæXt", "sˈɑːX "]:
    print("==", ctx)
    for name, (b, t) in cands.items():
        L.set("x", b, t)
        toks = [("x" if c == "X" else c) for c in ctx]
        a, d, f0, n = synth_full(L, toks)
        i = toks.index("x")
        print(f"{name:16s} dur={d[i+1]:2d} {cons_summary(a, d, i)}")
