from lab import *
P = PLab()
S = "ʔɒɢɒje ɢɒsemi ɢæbl ʔæz ɢoɾub ɢænd væ ɢæhve ɾɒ dæɾ ʔotɒɢe bɒɢ ɢæɾɒɾ dɒd"
F = {"ɡ": 1, "v": .5, "b": -.5, "ð": .5, "d": -.5}
R = lambda Bi, Ti: {"ɢ": {"B": Bi, "T": Ti}, "ʁ": {"B": {"ɡ": 1}, "T": F}}
vs = [P.cfg(rows=R({"ɡ": 1}, {"ɡ": .5, "ʔ": .5})),
      P.cfg(rows=R({"ɡ": 1}, {"ɡ": 1, "ʔ": .5, "k": -.5})),
      P.cfg(rows=R({"ɡ": 1}, {"ɡ": .5, "ʔ": .5, "v": .5, "b": -.5, "ð": .5, "d": -.5})),
      P.cfg(rows=R({"ʔ": 1}, {"ɡ": .5, "ʔ": .5}), q_lenis="postv")]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t14_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1]))[:150])
