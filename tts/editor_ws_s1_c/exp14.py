from lab import *
P = PLab()
S = "xɒhæɾe xube mæn xɒne ɾɒ xejli sæxt sɒxt væ ʔɒxæɾ xændid"
R = lambda B, T: {"x": {"B": B, "T": T}}
vs = [P.cfg(rows=R({"h": 1}, {"h": 2})),
      P.cfg(rows=R({"ʃ": 1}, {"h": 2, "k": 1, "t": -1})),
      P.cfg(rows=R({"ʃ": 1}, {"h": 3})),
      P.cfg(rows=R({"h": 1}, {"h": 2, "k": 1, "t": -1}), x=["x", "x"])]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t5_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
