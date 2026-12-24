"""The harness's own code, for your shrink.py and analysis scripts:
    load_full(device="cpu") -> (state, config)     the fixed-voice model (a dict of tensors) and its layout
    apply_cuts(state, config, cuts) -> (state, config)
    count_params(state) -> int
    compensation(state, stats, part, removed) -> numpy vector   the one allowed compensation formula
    load_stats(name="practice_fa") -> dict of numpy arrays"""
import json
import sys
from pathlib import Path

import numpy as np

_H = json.loads((Path(__file__).resolve().parent / "_harness.json").read_text(encoding="utf-8"))
if _H["repo"] not in sys.path:
    sys.path.insert(0, _H["repo"])

from tts_shrink.activity import compensation  # noqa: E402,F401
from tts_shrink.load import apply_cuts, count_params, load_fixed_state  # noqa: E402,F401

WS = Path(__file__).resolve().parent.parent


def load_full(device: str = "cpu"):
    return load_fixed_state(WS / "model" / "fixed_state.safetensors", WS / "model" / "layout.json", device)


def load_stats(name: str = "practice_fa") -> dict:
    return dict(np.load(WS / "stats" / f"{name}.npz"))
