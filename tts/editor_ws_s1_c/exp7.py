import json
from lab import *
P = PLab()
dev = json.load(open("dev/dev.json", encoding="utf-8"))
P.apply(P.cfg())
for dd in dev[:2]:
    a, d, tk = P.say(dd["ipa_str"], out=f"v0_{dd['id']}.wav")
    print(dd["id"], len(a)/24000, "s ; real:", sf.info(f"dev/{dd['id']}.wav").duration)
    print(" ".join(f"{t}{n}" for t, n in zip(tk, d[1:-1])))
