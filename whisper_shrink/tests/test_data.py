import numpy as np

from whisper_shrink import data


def test_practice_is_100_and_deterministic():
    a, b = data.practice_items(), data.practice_items()
    assert len(a) == 100 and [x["id"] for x in a] == [x["id"] for x in b]
    assert all(x["lang"] == "fa_ir" for x in a)


def test_contrast_30_each_language():
    c = data.contrast_items()
    assert sorted(c) == sorted(data.CONTRAST)
    assert all(len(v) == 30 for v in c.values())


def test_test_and_practice_disjoint():
    t, p = data.test_items(), data.practice_items()
    assert len(t) == 871
    assert not {x["id"] for x in t} & {x["id"] for x in p}
    assert not {x["sent"] for x in t} & {x["sent"] for x in p}


def test_audio_is_16k_float32():
    x = data.load_audio(data.practice_items()[0])
    assert x.dtype == np.float32 and x.ndim == 1 and 0 < len(x) / 16000 < 30
