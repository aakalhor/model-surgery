"""shrink(state, config, target_fraction) -> (state, config)

Cuts Whisper large-v3 down to a Farsi-only recognizer by structural removal only (no training, no fitting).
Everything is decided ahead of time and stored in cuts.json (built by make_cuts.py from the precomputed
activity statistics); this file only looks the plan up and applies it with cutlib.apply_cuts.

cuts.json layout:
  {"0.75": <apply_cuts dict>, "0.5": ..., "0.33": ..., "0.25": ...}
Each apply_cuts dict holds: kept vocabulary ids, kept heads per attention block, kept feed-forward units per
layer, and for every pruned feed-forward layer the ffn_mean compensation vector
(fc2.weight[:, removed] @ mean_act[removed], original weights, Farsi practice statistics).

Deterministic; loads no audio; reads no file except cuts.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))

import cutlib  # noqa: E402

EXTRA_FRACTIONS = []          # nothing below 0.25 works without training (see NOTES.md)
FRACTIONS = (0.75, 0.50, 0.33, 0.25)

_PLAN = None


def _plan():
    global _PLAN
    if _PLAN is None:
        _PLAN = json.loads((HERE / "cuts.json").read_text(encoding="utf-8"))
    return _PLAN


def _pick(target_fraction):
    """the plan built for the largest supported fraction that does not exceed the target"""
    plan = _plan()
    sizes = sorted(float(k) for k in plan)
    ok = [s for s in sizes if s <= float(target_fraction) + 1e-9]
    key = max(ok) if ok else min(sizes)
    for k in plan:
        if abs(float(k) - key) < 1e-9:
            return plan[k]
    raise KeyError(target_fraction)


def shrink(state, config, target_fraction):
    if float(target_fraction) >= 1.0:
        return cutlib.apply_cuts(state, config, {})
    cuts = _pick(target_fraction)
    return cutlib.apply_cuts(state, config, cuts)
