from lab import *
P = PLab()
S = "tehɾɒn ʃæhɾe mohemmi ʔæst væ ɢejmæte tæhsil dæɾ mæʃhæd xejli behtæɾ ʃod"
V0 = {**P.E.CFG["vowels"], "u": "uː"}
vs = [P.cfg(vowels=V0), P.cfg(vowels=V0, h_coda=["h", "h"], ej="eɪ", vowels_stressed={"i": "iː"}),
      P.cfg(vowels=V0, h_coda=["h", "ə"], ej="eɪ", tap_postc=["ɾ"])]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t16_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
