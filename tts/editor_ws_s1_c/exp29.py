from lab import *
P = PLab()
S = "tæhsil dæɾ ʔæsl mesle pol væ gol ʔæst ʔæmmɒ fæsle sɒle ʔævvæl dæɾɾe ɾɒ bæst"
V0 = P.E.CFG["vowels"]
vs = [P.cfg(l_coda=["l", "r"], h_coda=["h"]),
      P.cfg(l_coda=["ɭ"], rows={"ɭ": {"B": {"l": 1}, "T": {"l": 1, "ɛ": .7, "ʊ": -.7}}}, h_coda=["h"]),
      P.cfg(l_coda=["ɭ"], rows={"ɭ": {"B": {"l": 1}, "T": {"l": 1.5, "w": -.5}}}, h_coda=["h", "ə"]),
      P.cfg(vowels={**V0, "o": "o"}, h_coda=["h", "ə"])]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t18_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1]))[:130])
