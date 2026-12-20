import numpy as np
from lab import *
L = Lab()
r = {s: L.row(s) for s in "ɾəɹd"}
L.set("r", r["ɾ"][0], r["ə"][1])
def env(a, d, i0, i1):
    cs = np.concatenate([[0], np.cumsum(d)]) * 600
    s0, s1 = int(cs[i0 + 1]) - LEAD - 600, int(cs[i1 + 2]) - LEAD + 600
    e = np.array([10*np.log10(np.mean(a[s:s+120]**2) + 1e-10) for s in range(s0, s1, 60)])
    return " ".join(f"{int(x)}" for x in np.convolve(e, np.ones(3)/3, "same")[1:-1:2])
for pre, post in [("dˈæ", "ɛ ɹˈɑː"), ("bʊ", "ˈɑːn"), ("kˈɑː", "ɛ"), ("tæsævˈʊ", "ɛ mˈɑː")]:
    for sq in ["ɾ", "ɾɾ", "ɾrɾ", "ɾrɾɾ", "ɾɾrɾ", "ɾrɾrɾ"]:
        toks = list(pre) + list(sq) + list(post); a, d, f0, n = synth_full(L, toks)
        i0 = len(pre)
        print(f"{pre}[{sq}]{post:8s} dur={str(d[i0+1:i0+1+len(sq)]):12s} {env(a, d, i0, i0 + len(sq) - 1)}")
