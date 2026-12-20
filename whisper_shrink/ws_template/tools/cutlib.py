"""load_full(device="cuda"), apply_cuts(state, config, cuts), count_params(state) — the harness's own code."""
import json
import sys
from pathlib import Path

_H = json.loads((Path(__file__).resolve().parent / "_harness.json").read_text(encoding="utf-8"))
if _H["repo"] not in sys.path:
    sys.path.insert(0, _H["repo"])

from whisper_shrink.load import apply_cuts, count_params, load_full as _load_full  # noqa: E402

MODEL = Path(__file__).resolve().parent.parent / "model"


def load_full(device: str = "cuda"):
    return _load_full(device)
