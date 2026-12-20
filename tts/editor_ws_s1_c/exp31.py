import numpy as np
from lab import *
P = PLab(); P.apply(P.cfg())
L = P.L
r = {s: L.row(s) for s in ".,"}
S = "ʃomɒ ketɒb ɾɒ xɒndid"
ids = P.pm(split_ipa(S))
def run(name, tail):
    a, d, f0, n = synth_full(L, ids + tail)
    v = f0[f0 > 50]
    # f0 frames: 2 per duration frame; last word tokens
    k = len(ids) + 1; cs = np.cumsum(d) * 2
    seg = f0[int(cs[k - 6]):int(cs[k - 1])]; sv = seg[seg > 50]
    th = len(sv) // 3
    print(f"{name:12s} overall {v.mean():5.0f}Hz | last word: first third {sv[:th].mean():5.0f}  mid {sv[th:2*th].mean():5.0f}  last third {sv[2*th:].mean():5.0f}  final5 {sv[-5:].mean():5.0f}  len {len(a)/24000:.2f}s")
run("none", []); run(".", [L.vocab["."]]); run(",", [L.vocab[","]])
for w in [0.5, 1.0, 1.5, 2.0]:
    L.set("?", r["."][0] + w * (r[","][0] - r["."][0]), r["."][1] + w * (r[","][1] - r["."][1]))
    run(f"?=.+{w}(,-.)", [L.vocab["?"]])
L.set("?", r[","][0], r["."][1]); run("B=, T=.", [L.vocab["?"]])
L.set("?", 2 * r[","][0] - r["."][0], r["."][1]); run("B=2,-. T=.", [L.vocab["?"]])
