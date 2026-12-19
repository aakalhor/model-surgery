from lab import *
P = PLab()
S = "tævæssote modiɾ sɒʔæte hæft mɒde bist ɾɒ neveʃtænd"
vs = [P.cfg(), P.cfg(t_fix="secondary"), P.cfg(stress="all"), P.cfg(secondary=True)]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t3_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
