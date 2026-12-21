import json

import pytest

pytestmark = pytest.mark.vox


def test_spk_prompt_self(tmp_path):
    import shutil
    from tts_shrink import spk
    from tts_shrink.paths import PROMPT
    import soundfile as sf
    a, sr = sf.read(PROMPT)
    sf.write(tmp_path / "p.wav", a, sr)
    spk.main([str(tmp_path)])
    d = json.loads((tmp_path / "spk.json").read_text())
    assert d["p"] > 0.99
