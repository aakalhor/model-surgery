"""shrink(state, config, target_fraction) -> (state, config)

Pure structural removal chosen by reading the network's statistics (see NOTES.md); no training, no fitting.
Everything is read from cuts.json (next to this file): one apply_cuts dictionary per target fraction, with
  - kept MLP units per layer ("mlp") and the one allowed compensation, mlp_mean ("bias_add"),
  - dropped layers, kept attention groups/heads,
  - kept palette components and kept palette rank dimensions.
No tensor is changed other than through cutlib.apply_cuts.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))

EXTRA_FRACTIONS = [0.70]

_CUTS = None


def _cuts():
    global _CUTS
    if _CUTS is None:
        _CUTS = json.loads((HERE / "cuts.json").read_text(encoding="utf-8"))
    return _CUTS


def shrink(state, config, target_fraction):
    import cutlib
    table = _cuts()["fractions"]
    # the entry made for this fraction; otherwise the largest prepared size that does not exceed the request
    keys = sorted(table, key=float)
    exact = [k for k in keys if abs(float(k) - float(target_fraction)) < 1e-6]
    if exact:
        key = exact[0]
    else:
        below = [k for k in keys if float(k) <= float(target_fraction)]
        key = below[-1] if below else keys[0]
    return cutlib.apply_cuts(state, config, table[key])
