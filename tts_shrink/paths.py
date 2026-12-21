"""Shared locations for the VoXtream3 shrink study."""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "tts_shrink"
OUT = REPO / "tts_shrink" / "out"
ART = REPO / "tts_shrink" / "artifacts"
VOX = REPO / "data" / "raw" / "voxtream3"
PROMPT = REPO / "data" / "raw" / "voxtream3_prompts" / "fa" / "female.flac"
VENV_PY = REPO / "data" / "raw" / "venv_vox" / "Scripts" / "python.exe"


def ensure_free(gb: float, where: Path = REPO) -> None:
    free = shutil.disk_usage(where).free / 1e9
    if free < gb:
        raise RuntimeError(f"only {free:.1f} GB free on disk, need {gb} GB")
