"""shrink(state, config, target_fraction) -> (state, config)

Pure structural removal chosen by reading statistics and by measuring which parts can go (see NOTES.md).
Everything is in cuts.json (written by build_cuts.py): for each size one apply_cuts dict with the kept
palette components, kept MLP units per layer, dropped Mimi-transformer layers and the listed `mlp_mean`
compensation vectors (bias_add). No weight value is changed here other than by apply_cuts."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))
import cutlib  # noqa: E402

EXTRA_FRACTIONS = []          # nothing below 0.25 is worth scoring: the model is already broken at 0.33

_CUTS = None


def _recipes():
    global _CUTS
    if _CUTS is None:
        _CUTS = json.loads((HERE / "cuts.json").read_text(encoding="utf-8"))
    return _CUTS


def shrink(state, config, target_fraction):
    rec = _recipes()
    sizes = sorted(float(k) for k in rec)
    # the largest prepared recipe that is not above the requested fraction (each recipe fits fraction + 0.01)
    ok = [s for s in sizes if s <= float(target_fraction) + 1e-9]
    pick = max(ok) if ok else min(sizes)
    key = next(k for k in rec if float(k) == pick)
    return cutlib.apply_cuts(state, config, rec[key])
