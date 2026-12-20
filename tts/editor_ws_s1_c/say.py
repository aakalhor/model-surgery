"""say.py out_prefix "ipa1" "ipa2" ... : synthesize with the current edit.py CFG, print tokens+durations"""
import sys
from lab import *
P = PLab(); P.apply(P.cfg())
for k, ipa in enumerate(sys.argv[2:]):
    a, d, tk = P.say(ipa, out=f"{sys.argv[1]}_{k}.wav")
    print(round(len(a)/24000, 2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
