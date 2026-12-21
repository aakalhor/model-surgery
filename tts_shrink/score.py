"""[main env] Score a folder of clips: Farsi CER (strong Persian recognizer) and English-word hits
(multilingual Whisper large-v3, no forced language)."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch

from tts.eval.asr import PersianASR, _norm_fa, _to16k

WHISPER_ML = Path(__file__).resolve().parent.parent / "data" / "whisper_shrink" / "whisper-large-v3"


def pieces(a: np.ndarray, sr: int) -> list[np.ndarray]:
    """Cut clips over 28 s at the quietest 50 ms between 20 and 27 s (Whisper hears 30 s)."""
    out, s = [], 0
    while len(a) - s > 28 * sr:
        lo, hi, w = s + 20 * sr, s + 27 * sr, int(0.05 * sr)
        e = [np.abs(a[i:i + w]).mean() for i in range(lo, hi, w)]
        cut = lo + int(np.argmin(e)) * w
        out.append(a[s:cut])
        s = cut
    return out + [a[s:]]


def _read(clip_dir: Path, sid: str) -> tuple[np.ndarray, int]:
    a, sr = sf.read(Path(clip_dir) / f"{sid}.wav", dtype="float32", always_2d=False)
    return (a.mean(axis=1) if a.ndim > 1 else a), sr


@lru_cache(maxsize=1)
def _fa_asr() -> PersianASR:
    return PersianASR("whisper")


def farsi_cer(clip_dir, sents) -> dict:
    asr = _fa_asr()
    hyp, per = {}, {}
    for s in sents:
        a, sr = _read(clip_dir, s["id"])
        hyp[s["id"]] = " ".join(asr.transcribe(p, sr) for p in pieces(a, sr) if len(p) > sr // 10).strip()
        r, h = _norm_fa(s["text"]), _norm_fa(hyp[s["id"]])
        per[s["id"]] = float(jiwer.cer(r, h)) if h else 1.0
    refs = [_norm_fa(s["text"]) for s in sents]
    hyps = [_norm_fa(hyp[s["id"]]) or "-" for s in sents]
    return {"cer": float(jiwer.cer(refs, hyps)), "per_item": per, "hyp": hyp}


@lru_cache(maxsize=1)
def _ml():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(str(WHISPER_ML))
    model = WhisperForConditionalGeneration.from_pretrained(str(WHISPER_ML), use_safetensors=True,
                                                            torch_dtype=torch.float16).to("cuda").eval()
    return proc, model


def transcribe_any(a: np.ndarray, sr: int) -> str:
    proc, model = _ml()
    x = _to16k(a, sr)
    feats = proc(x, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", torch.float16)
    with torch.no_grad():
        ids = model.generate(feats, task="transcribe", max_new_tokens=225)
    return proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


def _flat_latin(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", s).lower())


def _flat_fa(s: str) -> str:
    return re.sub(r"\s+", "", _norm_fa(s))


def hit(word: str, fa: list[str], transcript: str) -> bool:
    """English word found in Latin letters (case, spaces, punctuation ignored) or in a listed Persian spelling."""
    w = _flat_latin(word)
    if w and w in _flat_latin(transcript):
        return True
    t = _flat_fa(transcript)
    return any(_flat_fa(f) and _flat_fa(f) in t for f in fa)


def english_hits(clip_dir, sents) -> dict:
    hyp, per, n_hit, n = {}, {}, 0, 0
    for s in sents:
        a, sr = _read(clip_dir, s["id"])
        hyp[s["id"]] = " ".join(transcribe_any(p, sr) for p in pieces(a, sr) if len(p) > sr // 10)
        hits = [hit(w["word"], w["fa"], hyp[s["id"]]) for w in s["en"]]
        per[s["id"]] = sum(hits) / len(hits)
        n_hit, n = n_hit + sum(hits), n + len(hits)
    return {"rate": n_hit / max(n, 1), "per_item": per, "hyp": hyp}


def release() -> None:
    from tts.eval.asr import release_models
    _fa_asr.cache_clear()
    _ml.cache_clear()
    release_models()
    torch.cuda.empty_cache()
