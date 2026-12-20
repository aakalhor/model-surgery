import pytest

from tts.eval.pairs import CARRIER_TEXT, carrier_ipa, load_pairs, pair_correct
from tts.inventory import split_ipa


def test_load_pairs():
    ps = load_pairs()
    assert len(ps) == 30
    p = ps[0]
    assert (p.contrast, p.a_word, p.a_ipa, p.b_word, p.b_ipa) == ("x/k", "خار", "xɒr", "کار", "kɒr")
    assert ps[19].a_ipa == "korre" and ps[19].b_ipa == "kære"


def test_carrier_ipa():
    assert carrier_ipa("xɒr") == split_ipa("kælæmeje xɒr ɾɒ begu.")
    assert CARRIER_TEXT.format("خار") == "کلمهٔ خار را بگو"


class ScoreASR:
    """Fake recognizer whose forced-choice log-likelihood favours texts containing `prefer`."""
    def __init__(self, prefer):
        self.prefer = prefer

    def score(self, audio, sr, texts):
        return [0.0 if self.prefer in t else -1.0 for t in texts]


def test_pair_decision_rule():
    assert pair_correct(ScoreASR("خار"), None, 24000, "خار", "کار")
    assert not pair_correct(ScoreASR("کار"), None, 24000, "خار", "کار")
    assert not pair_correct(ScoreASR("زز"), None, 24000, "خار", "کار")  # tie counts as wrong


class FakeASR:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio, sr):
        return self.text

    def score(self, audio, sr, texts):
        return [0.0 for _ in texts]


@pytest.fixture(scope="module")
def base():
    from tts.kokoro_io import load_base
    return load_base()


def test_unknown_symbol_raises(base):
    from tts.kokoro_io import UnknownSymbolError, tokens_from_ipa
    from tts.eval.run_eval import evaluate
    from tts.system import System

    bad = System("bad", base, lambda ipa: tokens_from_ipa(base, ["h", "Ж"]))
    with pytest.raises(UnknownSymbolError, match="Ж"):
        evaluate(bad, persian_asr=FakeASR(""), english_asr=FakeASR(""), en_wer_base=0.0, limit=1)


def test_out_of_range_id_raises(base):
    from tts.kokoro_io import UnknownSymbolError
    from tts.eval.run_eval import evaluate
    from tts.system import System

    bad = System("bad", base, lambda ipa: [999])
    with pytest.raises(UnknownSymbolError, match="999"):
        evaluate(bad, persian_asr=FakeASR(""), english_asr=FakeASR(""), en_wer_base=0.0, limit=1)


def test_en_ok_threshold(base):
    from tts.eval.run_eval import evaluate
    from tts.system import identity_system

    sysm = identity_system(base, "id")
    r = evaluate(sysm, persian_asr=FakeASR("سلام"), english_asr=FakeASR("the birch canoe"), en_wer_base=0.5, limit=1)
    assert r["en_ok"] == (r["en_wer"] - r["en_wer_base"] <= 0.01)
    assert set(r) >= {"cer_test", "cer_test_per_item", "pairs_acc", "pairs_acc_by_contrast", "en_wer", "en_wer_base", "en_ok"}


def test_scorable_pairs_drop_identical_spelling():
    from tts.eval.pairs import scorable_pairs
    ps = scorable_pairs()
    assert len(ps) == 29 and 20 not in [p.idx for p in ps]


def test_pair_stats_binomial():
    from tts.eval.pairs import pair_stats
    r = pair_stats(correct=6, n=8)
    assert r["n"] == 8 and abs(r["acc"] - 0.75) < 1e-9
    assert abs(r["p_one_sided"] - 0.14453125) < 1e-6   # P(X>=6 | n=8, 0.5)
    assert r["ci95"][0] < 0.75 < r["ci95"][1]


def test_paired_bootstrap_ci():
    import numpy as np
    from tts.eval.run_eval import paired_bootstrap
    a = np.full(100, 0.10)
    b = np.full(100, 0.20)
    lo, hi = paired_bootstrap(a, b)
    assert abs(lo + 0.10) < 1e-9 and abs(hi + 0.10) < 1e-9
    rng = np.random.default_rng(0)
    x = rng.random(100)
    lo, hi = paired_bootstrap(x, x + rng.normal(0, 0.01, 100))
    assert lo < 0 < hi
