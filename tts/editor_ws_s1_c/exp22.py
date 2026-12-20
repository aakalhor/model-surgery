from lab import *
P = PLab()
S = "ʔɒɢɒje ɢɒsemi ɢæbl ʔæz ɢoɾub ɢænd væ ɢæhve ɾɒ dæɾ ʔotɒɢe bɒɢ ɢæɾɒɾ dɒd"
R = lambda Ti, Tm: {"ɢ": {"B": {"ɡ": 1}, "T": Ti}, "ʁ": {"B": {"ɡ": 1}, "T": Tm}}
vs = [P.cfg(rows=R({"ɡ": 1}, {"ɡ": 1})),
      P.cfg(rows=R({"ɡ": 1.5, "d": -.5}, {"ɡ": 1.5, "d": -.5})),
      P.cfg(rows=R({"ɡ": 1, "ɔ": .5, "ə": -.5}, {"ɡ": 1, "v": .5, "b": -.5, "ð": .5, "d": -.5})),
      P.cfg(rows=R({"ɡ": .5, "k": .5, "ɔ": .5, "ə": -.5}, {"ɡ": .5, "k": .5, "ɔ": .5, "ə": -.5}))]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t12_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
