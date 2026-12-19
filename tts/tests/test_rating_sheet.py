import csv
import json

from tts.baselines.naive import naive_system
from tts.kokoro_io import load_base
from tts.rating_sheet import build_rating_sheet


def test_rating_sheet_is_blind(tmp_path):
    base = load_base()
    folder = build_rating_sheet([naive_system(base)], n=2, seed=1, root=tmp_path)
    wavs = sorted(folder.glob("*.wav"))
    assert len(wavs) == 2 * 2  # 2 sentences x (1 system + real anchor)
    assert not (folder / "key.json").exists()
    key = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    assert {k["system"] for k in key.values()} == {"naive", "real"}
    for w in wavs:
        assert "naive" not in w.name and "real" not in w.name
    rows = list(csv.DictReader((folder / "ratings.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 4 and set(rows[0]) >= {"file", "sentence", "naturalness_1to5", "understood_1to5"}
