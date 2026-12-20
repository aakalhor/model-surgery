"""Transcribe and score a set of clips; per-chunk cache so long passes resume after an interruption."""
from __future__ import annotations

import json
from pathlib import Path

import jiwer
import numpy as np

from tts.eval.asr import _norm_fa as norm, cer_fa  # noqa: F401  (shared Persian normalizer)
from whisper_shrink import decode
from whisper_shrink.data import load_audio, split_hash

OUT = Path(__file__).resolve().parent / "out"


def transcribe(sw, audios: list[np.ndarray], batch: int = 8) -> list[str]:
    md = str(getattr(sw, "model_dir", decode.MODEL_DIR))
    texts: list[str] = []
    for i in range(0, len(audios), batch):
        feats = decode.features(audios[i:i + batch], model_dir=md)
        texts += [decode.ids_to_text(ids, md) for ids in decode.greedy_ids(sw, feats)]
    return texts


def set_cer(refs: list[str], hyps: list[str]) -> float:
    """Character error rate over the pooled set (not a mean of per-clip rates)."""
    r = [norm(x) for x in refs]
    h = [norm(x) for x in hyps]
    return float(jiwer.cer(r, h))


def set_wer(refs: list[str], hyps: list[str]) -> float:
    return float(jiwer.wer([norm(x) for x in refs], [norm(x) or "-" for x in hyps]))


def score_set(sw, items, name: str, cache_dir=None, chunk: int = 64) -> dict:
    d = Path(cache_dir or OUT / "scores") / name / split_hash(items)
    d.mkdir(parents=True, exist_ok=True)
    hyp: dict[str, str] = {}
    for k in range(0, len(items), chunk):
        f = d / f"chunk_{k // chunk:04d}.json"
        part = items[k:k + chunk]
        if f.exists():
            got = json.loads(f.read_text(encoding="utf-8"))
        else:
            got = dict(zip([x["id"] for x in part], transcribe(sw, [load_audio(x) for x in part])))
            f.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
        hyp.update(got)
    refs = [x["text"] for x in items]
    hyps = [hyp[x["id"]] for x in items]
    return {"cer": set_cer(refs, hyps), "wer": set_wer(refs, hyps), "n": len(items),
            "per_item": {x["id"]: cer_fa(x["text"], hyp[x["id"]]) for x in items}, "hyp": hyp}
