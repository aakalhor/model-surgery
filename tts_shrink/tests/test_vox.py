import numpy as np
import pytest

pytestmark = pytest.mark.vox


@pytest.fixture(scope="module")
def three():
    from tts_shrink import sentences as S
    return S.practice_fa()[:3]


@pytest.fixture(scope="module")
def g():
    from tts_shrink import vox
    return vox.build_generator()


def test_fixed_voice_bit_identical(g, three):
    from tts_shrink import vox
    full = [vox.speak(g, s["text"], seed=1000 + i, voice=None)[0] for i, s in enumerate(three)]
    voice = vox.make_voice(g)
    n = vox.strip_fixed_voice(g, voice)
    fixed = [vox.speak(g, s["text"], seed=1000 + i, voice=voice)[0] for i, s in enumerate(three)]
    for a, b in zip(full, fixed):
        assert a.shape == b.shape and np.array_equal(a, b)
    print("N_fixed", n)
    assert 480e6 < n < 520e6
    names = [k for k, _ in g.mimi.named_parameters()] + [k for k, _ in g.mimi.named_buffers()]
    assert not any(k.startswith(("encoder.", "encoder_transformer.", "downsample.")) for k in names)
    assert not any("rvq_rest.vq" in k for k in names)
    assert g.ctx.spk_enc is None and g.ctx.mimi_prompt is None
    assert g.model.mog_codebooks.shape[0] == 3
    assert vox.count_system(g) == n


def test_generate_set_cap(g, three, tmp_path):
    from tts_shrink import vox
    voice = vox.make_voice(g)
    vox.strip_fixed_voice(g, voice)
    man = vox.generate_set(g, three[:1], tmp_path, voice, draw=0, cap={three[0]["id"]: 0.5})
    assert man[0]["stopped_by_cap"] and man[0]["audio_s"] <= 0.5 + 0.09
    assert (tmp_path / f"{three[0]['id']}.wav").exists()


def test_speak_stops_at_cap_on_endless_stream():
    from tts_shrink import vox

    class Endless:
        def generate_stream(self, **kw):
            while True:
                yield np.zeros(1920, np.float32), 0.0

    a, info = vox.speak(Endless(), "x", seed=0, voice=None, cap_s=1.0)
    assert info["stopped_by_cap"] and abs(len(a) / vox.SR - 1.0) < 0.09


def test_text_input_tags_english_only_in_farsi_with_latin():
    from tts_shrink import vox

    class G:
        languages = ["fa", "en", "tr", "hi", "ar"]

    assert vox.text_input(G(), "سلام دنیا", "fa") == "سلام دنیا"
    assert vox.text_input(G(), "hello world", "en") == "hello world"
    spans = vox.text_input(G(), "امروز یک meeting داشتیم", "fa")
    assert [c for c, _ in spans if c != "fa"] == ["en"] and any("meeting" in p for c, p in spans if c == "en")
