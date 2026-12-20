from lab import *
P = PLab()
S = "ɾefɒhe ʔedʒtemɒʔi væ tæʔɒvon bæʔd ʔæz ʔeʔlɒme moʔællem tævæssote væziɾ ʃoɾuʔ ʃod"
rows = {"ɽ": {"B": {"ɾ": .5, "ɹ": .5}, "T": {"ɾ": .5, "ɹ": .5}}}
vs = [
 P.cfg(glottal_mode="natural", vowels={**P.E.CFG["vowels"], "o": "o"}),
 P.cfg(glottal_mode="drop", vowels={**P.E.CFG["vowels"], "o": "ʊ"}, tap_initial=["ɹ"], tap_coda=["ɹ"]),
 P.cfg(glottal_mode="natural", vowels={**P.E.CFG["vowels"], "o": "oʊ"}, tap_initial=["ɽ"], tap_coda=["ɽ"], rows=rows),
]
parts = []
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t2_{k}.wav")
    print(" ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
