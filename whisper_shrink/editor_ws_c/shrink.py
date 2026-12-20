"""shrink(state, config, target_fraction): Whisper large-v3 cut down for Farsi by removing parts.

All choices (kept units / heads / layers / vocabulary and the ffn_mean compensation vectors) are in
cuts.json, one apply_cuts dictionary per fraction; build_cuts_json.py + make_cuts.py show how they were
chosen.  Nothing is trained or fitted; no audio is loaded; the only file read is cuts.json."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "tools") not in sys.path:
    sys.path.insert(0, str(HERE / "tools"))
import cutlib  # noqa: E402

EXTRA_FRACTIONS = [0.66, 0.6]
SUPPORTED = [0.75, 0.66, 0.6, 0.5, 0.33, 0.25]


def shrink(state, config, target_fraction):
    f = float(target_fraction)
    # the largest prepared size that does not exceed the request (0.01 tolerance for float noise)
    fits = [s for s in SUPPORTED if s <= f + 1e-6]
    key = max(fits) if fits else min(SUPPORTED)
    with open(HERE / "cuts.json", encoding="utf-8") as fh:
        cuts = json.load(fh)[str(key)]
    return cutlib.apply_cuts(state, config, cuts)
