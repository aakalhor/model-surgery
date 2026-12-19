import numpy as np
import pytest

from tts.kokoro_io import (UnknownSymbolError, build_from_state, english_ipa,
                           load_base, n_rows, synth, tokens_from_ipa)


@pytest.fixture(scope="module")
def base():
    return load_base()


def test_load_base_tables(base):
    sd = base.model_state()
    pl, te = base.table_names
    # v0.19's symbol list repeats "'" so id 174 has no symbol: rows = max id + 1 = 178
    assert sd[pl].shape[0] == n_rows(base.vocab) == 178
    assert sd[te].shape[0] == n_rows(base.vocab)


def test_synth_english_nonsilent(base):
    toks = tokens_from_ipa(base, english_ipa("The birch canoe slid on the smooth planks."))
    out = synth(base, toks)
    secs = len(out.audio) / base.sr
    assert 1.5 < secs < 6
    assert np.sqrt(np.mean(out.audio ** 2)) > 0.01
    assert len(out.durations) == len(toks)
    assert out.mel.shape[0] == 80


def test_synth_deterministic(base):
    toks = tokens_from_ipa(base, english_ipa("Glue the sheet to the dark blue background."))
    a, b = synth(base, toks).audio, synth(base, toks).audio
    assert np.array_equal(a, b)


def test_synth_rejects_too_long(base):
    with pytest.raises(ValueError, match="511"):
        synth(base, [16] * 511)


def test_tokens_from_ipa_unknown_raises(base):
    with pytest.raises(UnknownSymbolError, match="Ж"):
        tokens_from_ipa(base, ["h", "Ж"])


def test_build_from_state_grows(base):
    toks = tokens_from_ipa(base, english_ipa("It's easy to tell the depth of a well."))
    before = synth(base, toks).audio
    sd = base.model_state()
    pl, te = base.table_names
    sd[pl] = np.concatenate([sd[pl], sd[pl][-1:]])
    sd[te] = np.concatenate([sd[te], sd[te][-1:]])
    vocab = dict(base.vocab)
    vocab["NEW"] = n_rows(vocab)
    grown = build_from_state(base, sd, vocab)
    g = grown.model_state()
    assert g[pl].shape[0] == n_rows(base.vocab) + 1
    assert g[te].shape[0] == n_rows(base.vocab) + 1
    assert np.array_equal(synth(grown, toks).audio, before)
    assert len(synth(grown, [vocab["NEW"], toks[0]]).audio) > 0
