from lab import *
P = PLab()
S = "xɒhæɾe xube mæn xɒne ɾɒ xejli sæxt sɒxt væ ʔɒxæɾ xændid"
R = lambda B, T: {"x": {"B": B, "T": T}}
vs = [P.cfg(rows=R({"h": .5, "k": .5}, {"h": .5, "k": .5})),
      P.cfg(rows=R({"h": .65, "k": .35}, {"h": .65, "k": .35})),
      P.cfg(rows=R({"h": .5, "k": .5}, {"h": .5, "k": .5}), x=["x", "x"]),
      P.cfg(rows=R({"ʃ": 1.0}, {"h": .5, "k": .5}))]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t4_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
