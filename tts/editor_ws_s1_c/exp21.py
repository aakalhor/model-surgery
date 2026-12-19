from lab import *
P = PLab()
S = "ɾezɒ ɾuz ɾɒ dæɾ ɾɒhe ɾæʃt ɾæft væ bæɾgæʃt"
R = lambda B, T: {"ɽ": {"B": B, "T": T}}
ini = dict(tap_initial=["ɽ"], tap_prestress=["ɽ"], tap_postc=["ɽ"])
vs = [P.cfg(),
      P.cfg(rows=R({"ɾ": .5, "ɹ": .5}, {"ɾ": .5, "ɹ": .5}), **ini),
      P.cfg(rows=R({"ɹ": 1}, {"ɾ": .3, "ɹ": .7}), **ini),
      P.cfg(rows=R({"ɹ": 1}, {"ɹ": 1, "l": .5, "w": -.5}), **ini, tap_coda=["ɽ"])]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t11_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
