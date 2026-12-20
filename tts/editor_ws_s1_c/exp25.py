import numpy as np
from lab import *
L = Lab()
r = {s: L.row(s) for s in "ɾəɹdᵻɪnl"}
def cb(_ix, **w): return sum(c * r[s][_ix] for s, c in w.items())
def env(a, d, i0, i1):
    cs = np.concatenate([[0], np.cumsum(d)]) * 600
    s0, s1 = int(cs[i0 + 1]) - LEAD - 600, int(cs[i1 + 2]) - LEAD + 600
    e = np.array([10*np.log10(np.mean(a[s:s+120]**2) + 1e-10) for s in range(s0, s1, 60)])
    e = np.convolve(e, np.ones(3)/3, "same")
    dips = []
    for k in range(2, len(e) - 2):
        if e[k] == e[k-2:k+3].min():
            l = e[max(0, k-10):k].max(); rr = e[k+1:k+11].max()
            if min(l, rr) - e[k] > 3: dips.append((round(k*2.5), round(min(l, rr) - e[k], 1)))
    return dips, " ".join(f"{int(x)}" for x in e[::2])
rows = {"T=ə,B=ɾ": (dict(ɾ=1), dict(ə=1)), "T=.5ə.5ɾ,B=ɾ": (dict(ɾ=1), dict(ə=.5, ɾ=.5)), "T=ᵻ,B=ɾ": (dict(ɾ=1), dict(ᵻ=1))}
seqs = {"ɾ": "ɾ", "ɾɾ": "ɾɾ", "ɾəɾ": "ɾəɾ", "ɾɾɾ": "ɾɾɾ", "dɾ": "dɾ", "ɾdɾ": "ɾdɾ"}
for name, sq in seqs.items():
    toks = list("dˈæ") + list(sq) + list("ɛ ɹˈɑː"); a, d, f0, n = synth_full(L, toks)
    dips, e = env(a, d, 3, 3 + len(sq) - 1)
    print(f"{name:22s} dur={d[4:4+len(sq)]} dips(ms,depth)={dips}\n     {e}")
for rn, (bw, tw) in rows.items():
    L.set("r", cb(0, **bw), cb(1, **tw))
    for sq in ["ɾrɾ", "ɾrɾrɾ", "ɾrɾrɾrɾ"]:
        toks = list("dˈæ") + list(sq) + list("ɛ ɹˈɑː"); a, d, f0, n = synth_full(L, toks, f"tr_{len(sq)}.wav")
        dips, e = env(a, d, 3, 3 + len(sq) - 1)
        print(f"{rn} {sq:8s} dur={d[4:4+len(sq)]} dips(ms,depth)={dips}\n     {e}")
