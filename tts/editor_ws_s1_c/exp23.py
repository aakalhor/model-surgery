from lab import *
P = PLab()
S = "ʔɒɢɒje ɢɒsemi ɢæbl ʔæz ɢoɾub ɢænd væ ɢæhve ɾɒ dæɾ ʔotɒɢe bɒɢ ɢæɾɒɾ dɒd"
R = lambda Ti, Tm: {"ɢ": {"B": {"ɡ": 1}, "T": Ti}, "ʁ": {"B": {"ɡ": 1}, "T": Tm}}
F = {"ɡ": 1, "v": .5, "b": -.5, "ð": .5, "d": -.5}
vs = [P.cfg(rows=R({"ɡ": 1, "ɑ": .7, "i": -.7}, F)),
      P.cfg(rows=R(F, F)),
      P.cfg(rows=R({"ɡ": 1, "v": .75, "b": -.75, "ð": .75, "d": -.75}, {"ɡ": 1, "v": .75, "b": -.75, "ð": .75, "d": -.75})),
      P.cfg(rows=R({**F, "ɑ": .7, "i": -.7}, {**F, "ɑ": .7, "i": -.7}))]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t13_{k}.wav")
    qi = [i for i, t in enumerate(tk) if t in "ɢʁ"]
    print(round(len(a)/24000,2), " | ".join(cons_summary(a, d, i)[:42] for i in qi[:4]))
