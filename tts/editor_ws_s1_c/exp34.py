from lab import *
P = PLab()
S = "ɾezɒ ɾuz ɾædif ɾɒ did væ dæɾ ɾɒhe ɾæʃt ɾæft væ bæɾgæʃt"
R = lambda T: {"ɽ": {"B": {"ɹ": 1}, "T": T}}
al = dict(tap_initial=["ɽ"], tap_prestress=["ɽ"], tap_postc=["ɽ"], tap_coda=["ɽ"])
vs = [P.cfg(), P.cfg(rows=R({"ɹ": 1.5, "w": -.5}), **al), P.cfg(rows=R({"ɹ": 2, "w": -1}), **al), P.cfg(rows=R({"ɹ": 1.2, "ɾ": .3, "w": -.5}), **al)]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t24_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1]))[:140])
