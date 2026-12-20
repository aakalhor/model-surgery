from tts.inventory import (PERSIAN_PHONEMES, editor_english_sentences,
                           retention_sentences, split_ipa)


def test_inventory_matches_guide():
    assert PERSIAN_PHONEMES == tuple("p b t d k g ʔ ɢ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ r j æ e o ɒ i u".split())


def test_split_ipa_affricate():
    assert split_ipa("tʃɒj") == ["tʃ", "ɒ", "j"]


def test_split_ipa_word():
    assert split_ipa("kælæmeje") == ["k", "æ", "l", "æ", "m", "e", "j", "e"]


def test_split_ipa_marks_and_spaces():
    assert split_ipa("keˈtɒb dʒɒː") == ["k", "e", "ˈ", "t", "ɒ", "b", " ", "dʒ", "ɒ", "ː"]


def test_sentence_sets():
    r, e = retention_sentences(), editor_english_sentences()
    assert len(r) == 50 and len(e) == 50
    assert r[0] == "The birch canoe slid on the smooth planks."
    assert not set(r) & set(e)
