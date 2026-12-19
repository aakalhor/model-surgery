from lab import *
P = PLab()
S = "tæhsil dæɾ ʔæsl mesle pol væ gol ʔæst ʔæmmɒ fæsle sɒle ʔævvæl dæɾɾe ɾɒ bæst"
R = lambda a: {"ɭ": {"B": {"l": 1}, "T": {"l": 1, "j": a, "w": -a}}}
vs = [P.cfg(), P.cfg(l_coda=["l", "l"]), P.cfg(l_coda=["ɭ"], rows=R(.5)), P.cfg(l_coda=["ɭ"], rows=R(1.0))]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t17_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
