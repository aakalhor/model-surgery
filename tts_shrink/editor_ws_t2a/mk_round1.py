"""Round 1 probes: the 0.50 allocation of cuts.json applied to ONE part at a time (everything else intact)."""
import json
c = json.load(open("cuts.json"))["0.50"]
def part(p, comps=False):
    d = {"mlp": {k: v for k, v in c["mlp"].items() if k.startswith(p)},
         "bias_add": {k: v for k, v in c["bias_add"].items() if k.startswith(p)}}
    if comps:
        d["mog_components"] = c["mog_components"]
    return d
for name, p in (("phone", "phone_former"), ("temp", "temp_former"), ("dep", "dep_former"), ("mimi", "mimi_tr"), ("trunk", "mog.trunk")):
    json.dump(part(p), open(f"r1_{name}.json", "w"))
json.dump({"mog_components": c["mog_components"]}, open("r1_comps407.json", "w"))
