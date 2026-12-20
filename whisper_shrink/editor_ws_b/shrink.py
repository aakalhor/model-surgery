"""shrink(state, config, target_fraction) -> (state, config)

Structural removal only, no training.  Everything is read from cuts.json (next to this file), which
holds one apply_cuts-format dict per supported fraction:

    {"fractions": {"0.75": {drop_layers, heads, ffn, vocab, bias_add}, "0.5": {...}, ...}}

Every bias_add vector in cuts.json is the listed `ffn_mean` compensation for exactly the FFN units
removed from that layer (fc2.weight[:, removed] @ mean_act[removed], as tools/activity.py comp computes
it); nothing else is added, rescaled or fitted.  make_cuts.py is the script that wrote cuts.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))
import cutlib  # noqa: E402

EXTRA_FRACTIONS = []
SUPPORTED = [0.75, 0.5, 0.33, 0.25]

_CUTS = None


def _load():
    global _CUTS
    if _CUTS is None:
        _CUTS = json.loads((HERE / "cuts.json").read_text(encoding="utf-8"))["fractions"]
    return _CUTS


def pick(target_fraction):
    """The largest supported fraction that does not exceed the target (the smallest one if none)."""
    t = float(target_fraction)
    fr = sorted(float(k) for k in _load())
    ok = [f for f in fr if f <= t + 1e-9]
    return max(ok) if ok else fr[0]


def shrink(state, config, target_fraction):
    cuts = _load()
    f = pick(target_fraction)
    key = next(k for k in cuts if abs(float(k) - f) < 1e-9)
    return cutlib.apply_cuts(state, config, cuts[key])
