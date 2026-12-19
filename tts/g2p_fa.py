"""Frozen Persian G2P: Homo-GE2PE (MIT, byT5-small) -> IPA over PERSIAN_PHONEMES.

Chosen Dec 18, 2026, before any editing. Parsivar (the model's own normalizer) is not used because it
ships pickle resources; normalize_fa replaces it. Output: IPA phonemes, " " between words, and the
punctuation marks . , ? ! kept as tokens so a phoneme map can shape intonation. No stress marks
(the model gives none). Ezafe comes out as a separate e/je, as the model writes it.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "raw" / "homoge2pe" / "model"
PUNCT = (".", ",", "?", "!")
_PUNCT_MAP = {".": ".", "،": ",", ",": ",", "؛": ",", ";": ",", ":": ",", "؟": "?", "?": "?", "!": "!"}
_HARAKAT = re.compile("[\u064B-\u0652\u0670\u0640]")  # tanwin, fatha..sukun, superscript alef, tatweel
_DIGIT_LATIN = re.compile("[0-9\u06F0-\u06F9\u0660-\u0669A-Za-z]")
# Homo-GE2PE output alphabet -> IPA (found by running the model on known words)
_GE2PE = {"/": "æ", "a": "ɒ", "e": "e", "i": "i", "o": "o", "u": "u", "@": "ʔ", "$": "ʃ", "c": "tʃ",
          "j": "dʒ", ";": "ʒ", "q": "ɢ", "x": "x", "y": "j", "r": "ɾ", "h": "h", "g": "g", "b": "b",
          "p": "p", "t": "t", "d": "d", "k": "k", "f": "f", "v": "v", "s": "s", "z": "z", "m": "m",
          "n": "n", "l": "l"}

FIXED_SENTENCES = (
    "کتاب خوب روی میز است.",
    "خانهٔ ما نزدیک دریاست.",
    "سعید هر روز به مدرسه می‌رود.",
    "آب این چشمه خیلی سرد است.",
    "چرا امروز اینجا نشستی؟",
    "قلب او برای ژاله تند می‌زد.",
    "غم و شادی با هم می‌آیند.",
    "بعد از ظهر باران بارید.",
    "کرهٔ اسب در مزرعه می‌دوید.",
    "یک دانشجوی ایرانی در کتابخانه بود.",
    "شیر گرم را در لیوان ریختم.",
    "گل‌های باغ بوی خوشی دارند.",
    "او با دوستانش به کوه رفت.",
    "این پرسش را از استاد بپرس.",
    "ما فردا صبح زود حرکت می‌کنیم.",
    "رنگ آسمان در غروب سرخ است.",
    "خواهرم کتاب تازه‌ای خرید.",
    "چه کسی در را باز کرد؟",
    "پدربزرگ داستان‌های قدیمی می‌گفت.",
    "ژاله روی برگ‌ها نشسته بود.",
)


class G2PError(ValueError):
    pass


def normalize_fa(text: str) -> str:
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ى", "ی")
    text = _HARAKAT.sub("", text)
    return re.sub(r"[ \t\n]+", " ", text).strip()


def has_digits_or_latin(text: str) -> bool:
    return bool(_DIGIT_LATIN.search(text))


def strip_stress(toks: list[str]) -> list[str]:
    return [t for t in toks if t not in ("ˈ", "ˌ")]


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    m = T5ForConditionalGeneration.from_pretrained(str(MODEL_DIR), use_safetensors=True).to(dev).eval()
    return tok, m, dev


def _ge2pe(segments: list[str]) -> list[str]:
    import torch

    tok, m, dev = _model()
    with torch.no_grad():
        ids = tok(segments, padding=True, add_special_tokens=False, return_tensors="pt").to(dev)
        out = m.generate(**ids, num_beams=5, min_length=1, max_length=512, early_stopping=True)
    return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]


def _to_ipa(raw: str) -> list[str]:
    out = []
    for word in raw.replace("1", "").split():
        if out:
            out.append(" ")
        for ch in word:
            if ch not in _GE2PE:
                raise G2PError(f"unmapped G2P symbol {ch!r} in {raw!r}")
            out.append(_GE2PE[ch])
    return out


def g2p(text: str) -> list[str]:
    text = normalize_fa(text)
    if has_digits_or_latin(text):
        raise G2PError(f"digits or Latin letters are not supported: {text!r}")
    parts = re.split("([" + re.escape("".join(_PUNCT_MAP)) + "])", text)
    segs = [p.strip() for p in parts[0::2]]
    marks = [_PUNCT_MAP[p] for p in parts[1::2]]
    phon = dict(zip([s for s in segs if s], _ge2pe([s for s in segs if s]))) if any(segs) else {}
    out: list[str] = []
    for i, seg in enumerate(segs):
        if seg:
            if out and out[-1] != " ":
                out.append(" ")
            out.extend(_to_ipa(phon[seg]))
        if i < len(marks):
            out.append(marks[i])
    return out
