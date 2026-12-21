"""[main env] Reference point: the Fable-edited Kokoro-82M Persian model (Stage 1 run b) on the Farsi test
sentences, scored with the same recognizer (no speaker similarity: it has a different voice)."""
from __future__ import annotations

import importlib.util
import json

import jiwer
import numpy as np

from tts_shrink.paths import ART, REPO

EDIT = REPO / "tts" / "editor_ws_s1_b" / "edit.py"


def _edit_fn():
    spec = importlib.util.spec_from_file_location("kokoro_edit_b", EDIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.edit


def score_test(limit: int | None = None) -> dict:
    out = ART / "kokoro_ref.json"
    if out.exists() and limit is None:
        return json.loads(out.read_text(encoding="utf-8"))
    from tts.eval.asr import PersianASR, _norm_fa, release_models
    from tts.eval.run_eval import _tokens
    from tts.g2p_fa import g2p, has_digits_or_latin
    from tts.kokoro_io import load_base, synth
    from tts.system import system_from_edit
    from tts_shrink import sentences as S

    sys_ = system_from_edit(load_base(), _edit_fn(), "kokoro_b")
    sents = S.test_fa()[:limit]
    asr = PersianASR("whisper")
    refs, hyps, per, skipped = [], [], {}, []
    for s in sents:
        if has_digits_or_latin(s["text"]):
            skipped.append(s["id"])  # the Kokoro G2P has no number or Latin reading
            continue
        a = synth(sys_.base, _tokens(sys_, g2p(s["text"]))).audio
        h = asr.transcribe(a, sys_.base.sr)
        r, hn = _norm_fa(s["text"]), _norm_fa(h)
        per[s["id"]] = float(jiwer.cer(r, hn)) if hn else 1.0
        refs.append(r)
        hyps.append(hn or "-")
    release_models()
    res = {"system": "kokoro_b", "params": 82_000_000, "cer": float(jiwer.cer(refs, hyps)),
           "per_item": per, "skipped": skipped, "n": len(per)}
    if limit is None:
        ART.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
