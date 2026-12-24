import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from tts_shrink import score


def test_hit_latin_and_persian():
    assert score.hit("meeting", ["میتینگ"], "یک میتینگ داشتیم")
    assert score.hit("Friday", [], "next friday.")
    assert not score.hit("Friday", [], "فردا")
    assert score.hit("Wi-Fi", [], "the wifi password")
    assert score.hit("machine learning", ["ماشین لرنینگ"], "درباره ی ماشین‌لرنینگ")


def test_farsi_cer_on_bakeoff_clips(tmp_path):
    from tts_shrink.bakeoff.common import OUT, sentences
    sents = [{"id": f"{i:02d}", "text": s["text"], "en": []} for i, s in enumerate(sentences())][:6]
    for s in sents:
        shutil.copy(OUT / "voxtream" / "female" / f"{s['id']}.wav", tmp_path / f"{s['id']}.wav")
    r = score.farsi_cer(tmp_path, sents)
    assert r["cer"] < 0.06 and set(r["per_item"]) == {s["id"] for s in sents}


def test_caps_from_full():
    from tts_shrink import eval as E
    man = [{"id": "a", "audio_s": 4.0}, {"id": "b", "audio_s": 20.0}]
    assert E.caps_from(man) == {"a": 12.0, "b": 40.0}


def test_evaluate_cached(tmp_path, monkeypatch):
    from tts_shrink import eval as E
    calls = []
    sents = [{"id": "x1", "text": "سلام دنیا", "en": []}, {"id": "x2", "text": "خوب است", "en": []}]

    def fake_gen(system, set_name, cuts, draw, out_dir, cap_file):
        calls.append(("gen", draw))
        out_dir.mkdir(parents=True, exist_ok=True)
        for s in sents:
            sf.write(out_dir / f"{s['id']}.wav", np.zeros(2400, np.float32), 24000)
        (out_dir / "manifest.json").write_text(json.dumps(
            [{"id": s["id"], "audio_s": 0.1, "gen_s": 0.05, "first_audio_s": 0.01, "stopped_by_cap": False} for s in sents]))
        (out_dir / "system.json").write_text(json.dumps({"params": 7, "peak_mem_mb": 1.0}))

    def fake_spk(out_dir):
        calls.append(("spk",))
        (out_dir / "spk.json").write_text(json.dumps({s["id"]: 0.9 for s in sents}))

    monkeypatch.setattr(E, "_gen", fake_gen)
    monkeypatch.setattr(E, "_spk", fake_spk)
    monkeypatch.setattr(E, "_sents", lambda name: sents)
    monkeypatch.setattr(E, "SCORES", tmp_path / "scores")
    monkeypatch.setattr(E, "CLIPS", tmp_path / "clips")
    monkeypatch.setattr(E, "_cap_file", lambda *a, **k: None)  # caching only; caps are tested in test_run
    monkeypatch.setattr(score, "farsi_cer", lambda d, s: {"cer": 0.5, "per_item": {x["id"]: 0.5 for x in s}, "hyp": {x["id"]: "" for x in s}})
    r1 = E.evaluate("sys", "practice_fa", None, [0])
    n = len(calls)
    r2 = E.evaluate("sys", "practice_fa", None, [0])
    assert n == 2 and len(calls) == n
    assert r1 == r2 and r1["cer"] == 0.5 and r1["spk"] == pytest.approx(0.9) and r1["params"] == 7
    assert not list((tmp_path / "clips").rglob("*.wav"))  # clips deleted
