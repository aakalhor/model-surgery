import numpy as np
import pytest

from tts.kokoro_io import load_base, synth, tokens_from_ipa
from tts.system import identity_system, system_from_edit


@pytest.fixture(scope="module")
def base():
    return load_base()


def test_system_from_edit_does_not_mutate_base(base):
    pl = base.table_names[0]
    before = base.model_state()[pl].copy()

    def edit(state, vocab):
        state[pl][:] = 0
        return state, vocab, lambda ipa: tokens_from_ipa(base, ipa)

    s = system_from_edit(base, edit, "zero")
    assert np.array_equal(base.model_state()[pl], before)
    assert np.all(s.base.model_state()[pl] == 0)


def test_identity_system_tokens(base):
    s = identity_system(base, "id")
    assert s.phoneme_map(["h", "ə"]) == tokens_from_ipa(base, ["h", "ə"])
    assert len(synth(s.base, s.phoneme_map(list("hˈɛloʊ"))).audio) > 0
