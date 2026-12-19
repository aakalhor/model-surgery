from lab import *
P = PLab()
S = "mæn tʃænd ɾædife bolænd ɾɒ be hezɒɾ tumɒn xæɾidæm"
V0 = P.E.CFG["vowels"]
vs = [P.cfg(ae_nasal="ɐ"), P.cfg(ae_nasal="ʌ", vowels={**V0, "u": "uː", "i": "iː"}), P.cfg(ae_nasal="a", vowels={**V0, "u": "uː"})]
for k, c in enumerate(vs):
    a, d, tk = P.say(S, c, out=f"t10_{k}.wav")
    print(round(len(a)/24000,2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
