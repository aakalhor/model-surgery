from lab import *
P = PLab()
S = "xɒhæɾe xube mæn xɒne ɾɒ xejli sæxt sɒxt væ ʔɒxæɾ xændid"
R = lambda B, T: {"x": {"B": B, "T": T}}
vs = [P.cfg(rows=R({"ʃ": 1}, {"h": 2, "k": 1.5, "t": -1.5})),
      P.cfg(rows=R({"ʃ": 1}, {"h": 2, "k": 2, "t": -2})),
      P.cfg(rows=R({"ʃ": 1}, {"h": 2, "k": 1, "t": -1}), x=["x", "x"]),
      P.cfg(rows=R({"ʃ": 1}, {"h": 2, "k": 1, "t": -1, "ɡ": 1, "d": -1}))]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t6_{k}.wav")
    xi = [i for i, t in enumerate(tk) if t == "x"]
    print(round(len(a)/24000,2), " | ".join(cons_summary(a, d, i)[:50] for i in xi[:3]))
