"""Write cuts.json from the chosen named specs (specs.py -> build.py). Usage: python make_cuts.py 0.75=NAME 0.5=NAME ...
Analysis-side script: this is where stats/ and model/ are read. shrink.py reads only the resulting cuts.json."""
import json, sys
from pathlib import Path
import build, specs

HERE = Path(__file__).resolve().parent
out = {}          # cuts.json: {"<fraction>": <apply_cuts dict>} and nothing else
meta = {"specs": {}, "names": {}}
for arg in sys.argv[1:]:
    frac, name = arg.split("=")
    spec = specs.S[name]
    cuts = build.build(spec)
    fr, total, det = build.frac(cuts)
    assert fr <= float(frac) + 0.01, (frac, fr)
    out[frac] = cuts
    meta["specs"][frac] = spec
    meta["names"][frac] = name
    print(f"{frac}: {name} params {total:,} fraction {fr:.4f}")
(HERE / "cuts.json").write_text(json.dumps(out), encoding="utf-8")
(HERE / "cuts_specs.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")   # for readers; shrink.py never opens it
print("cuts.json bytes", (HERE / "cuts.json").stat().st_size)
