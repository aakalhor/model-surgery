from lab import *
P = PLab()
S = "dæɾ ʃomɒl filme sɒl ɾɒ didim væ pol ʔævvæl ʔæsl bud"
R = lambda T: {"ɭ": {"B": {"l": 1}, "T": T}}
vs = [P.cfg(), P.cfg(rows=R({"l": 2, "w": -1})), P.cfg(rows=R({"l": 1.5, "w": -.5, "ɛ": .7, "ʊ": -.7})), P.cfg(rows=R({"l": 2, "w": -1, "ɛ": .5, "ʊ": -.5}))]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t22_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1]))[:140])
