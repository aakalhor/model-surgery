from lab import *
L = Lab()
def meas(ipa, c, n=1):
    toks = list(ipa); a, d, f0, nn = synth_full(L, toks)
    i = toks.index(c); F = frames_of(a, d, i, i + n - 1, margin=1)
    un = F[:, 1] < 0.45; lo = F[:, 0] < F[:, 0].max() - 12
    return f"dur={str(d[i+1:i+n+1]):8s} unv {un.sum()*6.25:3.0f}ms clos {lo.sum()*6.25:3.0f}ms min {F[:,0].min():4.0f}dB"
for c in "ptkbdɡ":
    for pat in ["nˈæ{}ɛ mˈi", "næ{}ˈɑːn bˈi", "ʃˈi{}i dˈɑː", "sˈɑː{}ɛ", "bˈʊ{}"]:
        print(f"{c} {pat:14s} single: {meas(pat.format(c), c)}   double: {meas(pat.format(c+c), c, 2)}")
