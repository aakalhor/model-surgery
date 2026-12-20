import numpy as np
import pytest

from tts.baselines.closed_form import FEATURES, closed_form_fit, closed_form_system
from tts.baselines.naive import naive_system
from tts.inventory import PERSIAN_PHONEMES, split_ipa
from tts.kokoro_io import load_base


@pytest.fixture(scope="module")
def base():
    return load_base()


def test_naive_cannot_tell_x_from_k(base):
    m = naive_system(base).phoneme_map
    assert m(split_ipa("xɒr")) == m(split_ipa("kɒr"))


def test_naive_maps_every_persian_symbol(base):
    m = naive_system(base).phoneme_map
    for s in PERSIAN_PHONEMES + (" ", ".", ",", "?", "!"):
        if s == "ʔ":
            assert m([s]) == [], "spec 7.3: naive drops ʔ"
        else:
            assert m([s]), s


def test_naive_uses_ipa_g(base):
    m = naive_system(base).phoneme_map
    assert m(["g"]) == [base.vocab["ɡ"]]


def test_features_cover_persian_and_used_english():
    import json
    used = [r["symbol"] for r in json.load(open("tts/artifacts/row_audit.json", encoding="utf-8"))
            if r["english_count"] > 0]
    phon = [s for s in used if s not in " ,.?!ˈˌː̩"]
    assert set(phon) <= set(FEATURES)
    assert {"x", "ɢ", "r"} <= set(FEATURES)


def test_closed_form_keeps_english_rows(base):
    import json
    used = {r["index"] for r in json.load(open("tts/artifacts/row_audit.json", encoding="utf-8"))
            if r["english_count"] > 0}
    s = closed_form_system(base)
    a, b = base.model_state(), s.base.model_state()
    for name in base.table_names:
        for i in used:
            assert np.array_equal(a[name][i], b[name][i])


def test_closed_form_x_differs_from_k(base):
    s = closed_form_system(base)
    st = s.base.model_state()
    te = base.table_names[1]
    assert not np.allclose(st[te][base.vocab["x"]], st[te][base.vocab["k"]])
    m = s.phoneme_map
    assert m(split_ipa("xɒr")) != m(split_ipa("kɒr"))


def test_closed_form_loo_positive(base):
    fit = closed_form_fit(base)
    print("lambda", fit["lam"], "LOO cosine", fit["loo_cos"])
    assert fit["loo_cos"] > 0


def test_as_is_uses_existing_rows():
    from tts.baselines.naive import as_is_system
    from tts.kokoro_io import load_base
    b = load_base()
    s = as_is_system(b)
    v = b.vocab
    assert s.phoneme_map(["x", "r", "ɢ", "e", "o", "g"]) == [v["x"], v["r"], v["ɢ"], v["e"], v["o"], v["ɡ"]]
    st, o = s.base.model_state(), b.model_state()
    assert all((st[k] == o[k]).all() for k in o)


def test_closed_form_rows_at_trained_scale():
    """Ridge shrinks predictions toward the mean row (norm ~0.28 vs trained ~1.0); rows must be rescaled."""
    import numpy as np
    from tts.baselines.closed_form import TARGETS, closed_form_system
    from tts.baselines.common import used_symbols
    from tts.kokoro_io import load_base
    b = load_base()
    s = closed_form_system(b)
    st, o = s.base.model_state(), b.model_state()
    for name in b.table_names:
        med = np.median([np.linalg.norm(o[name][b.vocab[u]]) for u in used_symbols()])
        for t in TARGETS:
            assert abs(np.linalg.norm(st[name][b.vocab[t]]) / med - 1) < 0.01, (name, t)


def test_naive_drops_glottal_stop():
    """Spec §7.3: the naive map drops ʔ (ʔ is English-used, so the fallback alone never fired)."""
    from tts.baselines.naive import naive_system
    from tts.kokoro_io import load_base
    b = load_base()
    s = naive_system(b)
    assert s.phoneme_map(["ʔ", "æ", "b"]) == s.phoneme_map(["æ", "b"])


def test_rule_map_vowels_and_final_stress():
    from tts.baselines.naive import rule_map_system
    from tts.kokoro_io import load_base
    b = load_base()
    v = b.vocab
    s = rule_map_system(b)
    got = s.phoneme_map(["ʔ", "k", "e", "t", "ɒ", "b", " ", "x", "o", "b", "."])
    want = [v[c] for c in ["k", "ɛ", "t", "ˈ", "ɑ", "b", " ", "k", "ˈ", "ɔ", "b", "."]]
    assert got == want


def test_closed_form_map_is_naive_plus_own_rows():
    """Baselines 2/3 = the naive map (ʔ dropped, e→ɛ, ...) with their own rows for x, ɢ, r."""
    from tts.baselines.closed_form import closed_form_system
    from tts.baselines.naive import naive_system
    from tts.kokoro_io import load_base
    b = load_base()
    cf, nv = closed_form_system(b), naive_system(b)
    v = b.vocab
    assert cf.phoneme_map(["ʔ", "æ", "x", "ɢ", "r"]) == [v["æ"], v["x"], v["ɢ"], v["r"]]
    assert cf.phoneme_map(["k", "æ", "l", " ", "b"]) == nv.phoneme_map(["k", "æ", "l", " ", "b"])
