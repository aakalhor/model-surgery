import json

import pytest

from tts_shrink import sentences as S


def test_sizes():
    assert len(S.test_fa()) == 150
    assert len(S.practice_fa()) == 40
    c = S.contrast()
    assert sorted(c) == ["en_us", "hi_in", "tr_tr"]
    assert all(len(v) == 30 for v in c.values())


def test_disjoint():
    from whisper_shrink import data
    t = {s["id"] for s in S.test_fa()}
    p = {s["id"] for s in S.practice_fa()}
    bake = {x["sent"] for x in S._bakeoff_rows()}
    wpr = {x["sent"] for x in data.practice_items()}
    assert not (t & p) and not (p & bake) and not (p & wpr) and not (t & bake)
    texts_t = {s["text"] for s in S.test_fa()}
    assert not texts_t & {s["text"] for s in S.practice_fa()}


def test_deterministic():
    assert S.set_hash(S.test_fa()) == S.set_hash(S.test_fa())
    assert S.set_hash(S.practice_fa()) != S.set_hash(S.test_fa())


def test_cs_gated(tmp_path, monkeypatch):
    raw = json.loads(S.CS_FILE.read_text(encoding="utf-8"))
    raw["checked_by"] = None
    f = tmp_path / "cs.json"
    f.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(S, "CS_FILE", f)
    with pytest.raises(S.NotChecked):
        S.cs_test()
    raw["checked_by"] = "Amirali"
    f.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    t, p = S.cs_test(), S.cs_practice()
    assert len(t) == 50 and len(p) == 20
    assert not {s["id"] for s in t} & {s["id"] for s in p}


def test_cs_schema():
    raw = json.loads(S.CS_FILE.read_text(encoding="utf-8"))
    sents = raw["sentences"]
    assert len(sents) == 70
    assert len({s["text"] for s in sents}) == 70
    for s in sents:
        assert 1 <= len(s["en"]) <= 3
        for w in s["en"]:
            assert w["word"] in s["text"]
            assert w["word"].isascii()
            assert len(w["fa"]) >= 1 and all(not x.isascii() for x in w["fa"])
