import numpy as np
import pytest
import soundfile as sf

from tts.eval.asr import EnglishASR, PersianASR, cer_fa, release_models, wer_en


@pytest.fixture(autouse=True)
def _one_model_at_a_time():
    yield
    release_models()


def test_cer_identical():
    assert cer_fa("سلام", "سلام") == 0


def test_cer_normalizes_letters():
    assert cer_fa("كتاب", "کتاب") == 0


def test_cer_zwnj_equals_space():
    assert cer_fa("می\u200cروم", "می روم") == 0


def test_cer_ignores_punctuation():
    assert cer_fa("سلام، دنیا.", "سلام دنیا") == 0


def test_cer_counts_errors():
    assert cer_fa("کار", "خار") == pytest.approx(1 / 3)


def test_wer_en_normalizes():
    assert wer_en("Hello, world.", "hello world") == 0


def test_ctc_real_dev_ceiling():
    from tts.data_mana import load_clip, split_items

    asr = PersianASR("ctc")
    cers = [cer_fa(it["text"], asr.transcribe(load_clip(it["id"], 16000), 16000)) for it in split_items("dev")]
    assert np.mean(cers) < 0.25


def test_whisper_real_dev_ceiling():
    from tts.data_mana import load_clip, split_items

    asr = PersianASR("whisper")
    items = split_items("dev")[:2]
    cers = [cer_fa(it["text"], asr.transcribe(load_clip(it["id"], 16000), 16000)) for it in items]
    assert np.mean(cers) < 0.25


def test_english_asr_on_kokoro():
    a, sr = sf.read("tts/out/english_check.wav", dtype="float32")
    hyp = EnglishASR().transcribe(a, sr)
    assert wer_en("The birch canoe slid on the smooth planks.", hyp) < 0.10


def test_forced_choice_prefers_true_text_on_real_audio():
    """On a real dev recording, both recognizers must prefer the true transcript over a one-word swap."""
    from tts.data_mana import load_clip, split_items
    it = split_items("dev")[0]
    words = it["text"].split()
    wrong = " ".join(words[:-1] + ["کار"])
    audio = load_clip(it["id"], 16000)
    for kind in ("ctc", "whisper"):
        ll_true, ll_wrong = PersianASR(kind).score(audio, 16000, [it["text"], wrong])
        assert ll_true > ll_wrong, kind
        release_models()
