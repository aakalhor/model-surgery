"""ASR scorers. Persian: light CTC (editor's asr_check, quick checks) and Whisper fine-tune (final CER).
English: wav2vec2-base-960h (retention). All weights load as safetensors; the CTC model's original
pytorch_model.bin is converted once with torch.load(weights_only=True).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import jiwer
import numpy as np
import torch

from tts.g2p_fa import normalize_fa

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
DIRS = {"ctc": RAW / "asr_ctc_fa", "whisper": RAW / "asr_whisper_fa", "en": RAW / "asr_en"}
MODEL_IDS = {"ctc": "jonatasgrosman/wav2vec2-large-xlsr-53-persian@234714078a",
             "whisper": "BuzzASR/persian@3903cb82fd", "en": "facebook/wav2vec2-base-960h@22aad52d43"}
_DEV = "cuda" if torch.cuda.is_available() else "cpu"
_PUNCT_FA = re.compile(r"[^\w\s]|_", re.UNICODE)


def _norm_fa(s: str) -> str:
    s = normalize_fa(s).replace("\u200c", " ")
    s = _PUNCT_FA.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def cer_fa(ref: str, hyp: str) -> float:
    r, h = _norm_fa(ref), _norm_fa(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return float(jiwer.cer(r, h))


def wer_en(ref: str, hyp: str) -> float:
    def n(s):
        return re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()

    return float(jiwer.wer(n(ref), n(hyp)))


def _to16k(audio: np.ndarray, sr: int) -> np.ndarray:
    from tts.data_mana import _resample

    return _resample(np.asarray(audio, dtype=np.float32), sr, 16000)


def _ensure_ctc_safetensors(d: Path) -> None:
    st = d / "model.safetensors"
    if not st.exists():
        from safetensors.torch import save_file

        sd = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True)
        save_file({k: v.contiguous() for k, v in sd.items()}, str(st))


@lru_cache(maxsize=None)
def _ctc(kind: str):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    d = DIRS[kind]
    if kind == "ctc":
        _ensure_ctc_safetensors(d)
    proc = Wav2Vec2Processor.from_pretrained(str(d))
    model = Wav2Vec2ForCTC.from_pretrained(str(d), use_safetensors=True).to(_DEV).eval()
    return proc, model


@lru_cache(maxsize=1)
def _whisper():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    d = DIRS["whisper"]
    proc = WhisperProcessor.from_pretrained(str(d))
    dtype = torch.float16 if _DEV == "cuda" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(str(d), use_safetensors=True, torch_dtype=dtype).to(_DEV).eval()
    return proc, model, dtype


def _ctc_transcribe(kind: str, audio: np.ndarray, sr: int) -> str:
    proc, model = _ctc(kind)
    x = proc(_to16k(audio, sr), sampling_rate=16000, return_tensors="pt").input_values.to(_DEV)
    with torch.no_grad():
        ids = model(x).logits.argmax(-1)
    return proc.batch_decode(ids)[0]


@lru_cache(maxsize=1)
def _whisper_specials() -> dict[str, int]:
    import json

    return json.loads((DIRS["whisper"] / "added_tokens.json").read_text(encoding="utf-8"))


class PersianASR:
    def __init__(self, kind: Literal["ctc", "whisper"]):
        if kind not in ("ctc", "whisper"):
            raise ValueError(kind)
        self.kind = kind

    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        if self.kind == "ctc":
            return _ctc_transcribe("ctc", audio, sr)
        proc, model, dtype = _whisper()
        feats = proc(_to16k(audio, sr), sampling_rate=16000, return_tensors="pt").input_features.to(_DEV, dtype)
        with torch.no_grad():
            # transformers 5 misreads this fine-tune's special-token ids (gives 1, 3, 7...), so take them
            # from the model's own added_tokens.json and decode only ordinary text tokens
            sp = _whisper_specials()
            # start token only: the fine-tune picks its own language/task tokens. On the 5 dev clips this
            # gave CER 0.085 vs 0.184 (start,fa,transcribe) and 0.292 (+notimestamps)
            prompt = [sp["<|startoftranscript|>"]]
            dec = torch.tensor([prompt], device=_DEV)
            ids = model.generate(feats, decoder_input_ids=dec, eos_token_id=sp["<|endoftext|>"],
                                 num_beams=1, max_new_tokens=200)[0].tolist()
        text_ids = [i for i in ids[len(prompt):] if i < sp["<|endoftext|>"]]
        return proc.tokenizer.decode(text_ids).strip()


class EnglishASR:
    def transcribe(self, audio: np.ndarray, sr: int) -> str:
        return _ctc_transcribe("en", audio, sr)


def release_models() -> None:
    """Drop loaded ASR models (RAM on this machine is tight; hold one recognizer at a time)."""
    import gc

    _ctc.cache_clear()
    _whisper.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
