from lab import *
P = PLab()
S = "tæhsil dæɾ ʔæsl mesle pol væ gol ʔæst ʔæmmɒ fæsle sɒle ʔævvæl dæɾɾe ɾɒ bæst"
rel = lambda T: {"ɺ": {"B": {"ɾ": 1}, "T": T}}
vs = [P.cfg(l_coda=["l", "ɺ"], rows=rel({"ᵻ": 1}), h_coda=["h"]),
      P.cfg(l_coda=["l", "ɺ"], rows=rel({"ɛ": 1}), h_coda=["h"]),
      P.cfg(l_coda=["ɭ", "ɺ"], rows={**rel({"ᵻ": 1}), "ɭ": {"B": {"l": 1}, "T": {"l": 1.5, "w": -.5}}}, h_coda=["h"]),
      P.cfg(l_coda=["l", "ɺ"], rows=rel({"ᵻ": .5, "l": .5}), h_coda=["h"])]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t19_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1]))[:130])
