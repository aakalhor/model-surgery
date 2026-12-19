import json, sys
from lab import *
P = PLab(); P.apply(P.cfg())
dev = {d["id"]: d for d in json.load(open("dev/dev.json", encoding="utf-8"))}
for i in sys.argv[1:]:
    a, d, tk = P.say(dev[i]["ipa_str"], out=f"d_{i}.wav")
    print(i, round(len(a)/24000, 2), " ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
