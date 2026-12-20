"""Score a System: Persian test CER, minimal pairs, English retention."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tts.data_mana import load_clip, split_items
from tts.eval.asr import EnglishASR, PersianASR, cer_fa, release_models, wer_en
from tts.eval.pairs import carrier_ipa, pair_correct, scorable_pairs
from tts.inventory import retention_sentences
from tts.kokoro_io import UnknownSymbolError, english_ipa, n_rows, synth, tokens_from_ipa
from tts.system import System

ART = Path(__file__).resolve().parents[1] / "artifacts"
EN_BASE = ART / "en_wer_base.json"
EN_TOLERANCE = 0.01  # spec: within 1 point


def _tokens(system: System, ipa: list[str]) -> list[int]:
    toks = system.phoneme_map(ipa)
    rows = n_rows(system.base.vocab)
    for t in toks:
        if not (0 <= int(t) < rows):
            raise UnknownSymbolError(f"token id {t}")
    return [int(t) for t in toks]


def _save(out_dir, name, audio, sr):
    if out_dir is not None:
        import soundfile as sf
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        sf.write(Path(out_dir) / f"{name}.wav", audio, sr)


def english_wer(base, asr=None, limit=None) -> float:
    asr = asr or EnglishASR()
    sents = retention_sentences()[:limit]
    w = [wer_en(s, asr.transcribe(synth(base, tokens_from_ipa(base, english_ipa(s))).audio, base.sr)) for s in sents]
    return float(np.mean(w))


def base_english_wer() -> float:
    if EN_BASE.exists():
        return json.loads(EN_BASE.read_text())["en_wer_base"]
    from tts.kokoro_io import load_base
    v = english_wer(load_base())
    release_models()
    EN_BASE.write_text(json.dumps({"en_wer_base": v}))
    return v


def evaluate(system: System, scorer: str = "whisper", out_dir=None, persian_asr=None, english_asr=None,
             en_wer_base: float | None = None, limit: int | None = None) -> dict:
    sr = system.base.sr
    # synthesize everything first (fails fast on unknown symbols), then score with one ASR at a time
    test = split_items("test")[:limit]
    test_audio = []
    for it in test:
        a = synth(system.base, _tokens(system, it["ipa"])).audio
        test_audio.append(a)
        _save(out_dir, f"test_{it['id']}", a, sr)
    pairs = scorable_pairs()[:limit]
    pair_audio = []
    for p in pairs:
        for w, ipa, other in ((p.a_word, p.a_ipa, p.b_word), (p.b_word, p.b_ipa, p.a_word)):
            a = synth(system.base, _tokens(system, carrier_ipa(ipa))).audio
            pair_audio.append((p, w, other, a))
            _save(out_dir, f"pair{p.idx:02d}_{w}", a, sr)

    asr = persian_asr or PersianASR(scorer)
    per_item = {it["id"]: cer_fa(it["text"], asr.transcribe(a, sr)) for it, a in zip(test, test_audio)}
    by_c = defaultdict(list)
    for p, w, other, a in pair_audio:
        by_c[p.contrast].append(pair_correct(asr, a, sr, w, other))
    if persian_asr is None:
        release_models()

    en = english_wer(system.base, english_asr, limit)
    if english_asr is None:
        release_models()
    base_en = base_english_wer() if en_wer_base is None else en_wer_base
    allp = [x for v in by_c.values() for x in v]
    return {
        "system": system.name, "scorer": scorer,
        "cer_test": float(np.mean(list(per_item.values()))), "cer_test_per_item": per_item,
        "pairs_acc": float(np.mean(allp)), "pairs_acc_by_contrast": {k: float(np.mean(v)) for k, v in by_c.items()},
        "en_wer": en, "en_wer_base": base_en, "en_ok": bool(en - base_en <= EN_TOLERANCE),
    }


def reference_points(scorer: str = "whisper") -> dict:
    """CER of the real ManaTTS recordings of the test sentences (the ceiling)."""
    asr = PersianASR(scorer)
    per = {it["id"]: cer_fa(it["text"], asr.transcribe(load_clip(it["id"], 16000), 16000)) for it in split_items("test")}
    release_models()
    return {"scorer": scorer, "cer_real": float(np.mean(list(per.values()))), "cer_real_per_item": per}


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% CI of mean(a - b) over items, resampling items with replacement (a, b: per-item CER, same order)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
