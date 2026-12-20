import pytest

from tts.g2p_fa import (FIXED_SENTENCES, PUNCT, G2PError, g2p, has_digits_or_latin,
                        normalize_fa, strip_stress)
from tts.inventory import PERSIAN_PHONEMES


def test_normalize_arabic_letters():
    assert normalize_fa("كتاب علي") == "کتاب علی"


def test_normalize_strips_tatweel_harakat():
    assert normalize_fa("کـــتَابُ  خوب") == "کتاب خوب"


def test_normalize_keeps_zwnj():
    assert normalize_fa("می\u200cروم") == "می\u200cروم"


def test_has_digits_or_latin():
    assert has_digits_or_latin("سال ۱۴۰۳")
    assert has_digits_or_latin("سال 1403")
    assert has_digits_or_latin("hello سلام")
    assert not has_digits_or_latin("سلام")


def test_g2p_inventory():
    allowed = set(PERSIAN_PHONEMES) | {"ˈ", " "} | set(PUNCT)
    assert len(FIXED_SENTENCES) == 20
    for s in FIXED_SENTENCES:
        toks = g2p(s)
        assert toks, s
        assert set(toks) <= allowed, (s, set(toks) - allowed)


def test_g2p_words():
    assert strip_stress(g2p("کتاب")) == ["k", "e", "t", "ɒ", "b"]
    assert g2p("خانه")[0] == "x"
    assert "ʔ" in g2p("سعید")
    assert g2p("چای")[0] == "tʃ"


def test_g2p_keeps_question_mark():
    assert g2p("چرا اینجا نشستی؟")[-1] == "?"


def test_g2p_rejects_latin_and_digits():
    with pytest.raises(G2PError):
        g2p("سال 1403")
