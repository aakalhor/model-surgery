import numpy as np
from lab import *
L = Lab()
r = {s: L.row(s) for s in "khfsʃθptbdvzɡʒðɹɾlʔnm"}
def comb(**w):
    b = sum(c * r[s][0] for s, c in w.items()); t = sum(c * r[s][1] for s, c in w.items()); return b, t
cands = {
 "k": comb(k=1), "h": comb(h=1),
 "kh.5": comb(k=.5, h=.5),
 "k+f-p": comb(k=1, f=1, p=-1),
 "k+θ-t": comb(k=1, θ=1, t=-1),
 ".33k.33h.33f": comb(k=1/3, h=1/3, f=1/3),
}
ctx = "bˈɑːXɑː dˈiXi Xˈɑːn mˈæXt"
items = []
for name, (b, t) in cands.items():
    L.set("x", b, t)
    toks = [("x" if c == "X" else c) for c in ctx]
    a, d, f0, n = synth_full(L, toks)
    items.append((name, a, d, toks))
panel2(items[:3], "x_p1.png"); panel2(items[3:], "x_p2.png")
