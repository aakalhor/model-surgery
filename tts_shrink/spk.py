"""[venv_vox] Speaker similarity of every clip in a folder to the female prompt (pinned ReDimNet2).
CLI: python -m tts_shrink.spk <clip_dir>  → <clip_dir>/spk.json {id: cosine}"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf
import torch

from tts_shrink.bakeoff import vox_setup
from tts_shrink.paths import PROMPT
from voxtream.utils.generator.prompt import extract_speaker_template


def _emb(enc, path: Path) -> torch.Tensor:
    a, sr = sf.read(path, dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    e = extract_speaker_template(torch.from_numpy(a).unsqueeze(0), sr, enc, 16000, "cuda", torch.float32)
    return e.float().flatten()


def main(argv=None) -> int:
    d = Path((argv or sys.argv[1:])[0])
    enc = vox_setup._spk(None, "cuda", torch.float32)
    p = _emb(enc, PROMPT)
    out = {w.stem: float((_emb(enc, w) * p).sum()) for w in sorted(d.glob("*.wav"))}
    (d / "spk.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
