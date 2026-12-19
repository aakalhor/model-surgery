from lab import *
L = Lab()
syms = "tdɾkɡpbhsnʔə"
r = {s: L.row(s) for s in syms}
def cb(ix, **w): return sum(c * r[s][ix] for s, c in w.items())
def setrow(sym, bw, tw): L.set(sym, cb(0, **bw), cb(1, **tw))
tests = {
 "t plain": ("sɑːˈætɛ hˈæft", None), "t word-init (ref)": ("sɑːˈæ tɛ hˈæft", None), "tt": ("sɑːˈættɛ hˈæft", None),
 "t stressed-next": ("sɑːˈætˈɛ hˈæft", None),
 "T=t+.5(t-ɾ)": ("sɑːˈæʈɛ hˈæft", (dict(t=1), dict(t=1.5, ɾ=-.5))),
 "T,B=t+.5(t-ɾ)": ("sɑːˈæʈɛ hˈæft", (dict(t=1.5, ɾ=-.5), dict(t=1.5, ɾ=-.5))),
 "T,B=t+1(t-ɾ)": ("sɑːˈæʈɛ hˈæft", (dict(t=2, ɾ=-1), dict(t=2, ɾ=-1))),
 "T=1.3t": ("sɑːˈæʈɛ hˈæft", (dict(t=1), dict(t=1.3))),
 "T=t+.5(k-ɡ)": ("sɑːˈæʈɛ hˈæft", (dict(t=1), dict(t=1, k=.5, ɡ=-.5))),
 "T=t+.5(t-d)": ("sɑːˈæʈɛ hˈæft", (dict(t=1), dict(t=1.5, d=-.5))),
 "T,B=t+.5(t-d)": ("sɑːˈæʈɛ hˈæft", (dict(t=1.5, d=-.5), dict(t=1.5, d=-.5))),
 "th": ("sɑːˈæthɛ hˈæft", None),
}
for name, (ipa, rec) in tests.items():
    if rec: setrow("ʈ", *rec)
    toks = list(ipa); a, d, f0, n = synth_full(L, toks)
    i = 6 if toks[6] != " " else 7
    i1 = i + (1 if toks[i+1] in "th" and toks[i+1] != "ɛ" else 0)
    F = frames_of(a, d, i, i1, margin=1)
    un = F[:, 1] < 0.45
    print(f"{name:20s} dur={d[i+1:i1+2]} unvoiced {un.sum()*6.25:4.0f}ms  min dB {F[:,0].min():4.0f}  max HF share {100*F[:,5].max():3.0f}%  dB@unv {F[un,0].mean() if un.any() else 0:4.0f}")
print("--- d")
tests = {
 "d plain": ("mˈɑːdɛ bˈist", None), "d word-init": ("mˈɑː dɛ bˈist", None), "dd": ("mˈɑːddɛ bˈist", None),
 "T,B=d+.5(d-ɾ)": ("mˈɑːɖɛ bˈist", (dict(d=1.5, ɾ=-.5), dict(d=1.5, ɾ=-.5))),
 "T,B=d+1(d-ɾ)": ("mˈɑːɖɛ bˈist", (dict(d=2, ɾ=-1), dict(d=2, ɾ=-1))),
 "T=d+.5(d-ɾ)": ("mˈɑːɖɛ bˈist", (dict(d=1), dict(d=1.5, ɾ=-.5))),
 "ɾ (ref flap)": ("mˈɑːɾɛ bˈist", None),
}
for name, (ipa, rec) in tests.items():
    if rec: setrow("ɖ", *rec)
    toks = list(ipa); a, d, f0, n = synth_full(L, toks)
    i = 4 if toks[4] != " " else 5
    i1 = i + (1 if toks[i+1] == "d" else 0)
    F = frames_of(a, d, i, i1, margin=1)
    lo = F[:, 0] < F[:, 0].max() - 12
    print(f"{name:20s} dur={d[i+1:i1+2]} closure(<max-12dB) {lo.sum()*6.25:4.0f}ms  min dB {F[:,0].min():4.0f} max dB {F[:,0].max():4.0f} min voi {F[:,1].min():.2f}")
