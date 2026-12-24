"""shrink(state, config, target_fraction) -> (state, config)

Pure structural removal with cutlib.apply_cuts, driven by cuts.json (the only file read).
cuts.json holds one apply_cuts dict per target fraction: kept palette components, kept MLP units per layer,
dropped layers and the mlp_mean compensation vectors (bias_add).  No other tensor is changed.
Deterministic; loads no audio; no training or fitting of any kind."""
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE / "tools") not in sys.path:
    sys.path.insert(0, str(_HERE / "tools"))
import cutlib  # noqa: E402

EXTRA_FRACTIONS = [0.65]   # measured inside the bar on practice; 0.60 is on the edge (see NOTES.md)

_CUTS = None


def _cuts():
    global _CUTS
    if _CUTS is None:
        _CUTS = json.loads((_HERE / "cuts.json").read_text(encoding="utf-8"))
    return _CUTS


def shrink(state, config, target_fraction):
    cuts = _cuts()
    # use the largest prepared cut that is not larger than the requested fraction
    keys = sorted(cuts, key=float)
    fit = [k for k in keys if float(k) <= float(target_fraction) + 1e-9]
    if not fit:
        fit = keys[:1]
    return cutlib.apply_cuts(state, config, cuts[fit[-1]])
