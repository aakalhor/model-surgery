import textwrap

import pytest

from tts.score_edit import score_edit

HEAD = """
import numpy as np
NAIVE = {"x": "k", "ɢ": "ɡ", "g": "ɡ", "r": "ɹ"}
def _map(vocab):
    def m(ipa):
        out = []
        for s in ipa:
            s = NAIVE.get(s, s)
            out.extend(vocab[c] for c in s)
        return out
    return m
"""


def _ws(tmp_path, body):
    ws = tmp_path / "editor_ws_s1_t"
    ws.mkdir()
    (ws / "edit.py").write_text(HEAD + textwrap.dedent(body), encoding="utf-8")
    return ws


def test_score_rejects_nondeterministic_edit(tmp_path):
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        k = "text_encoder.embedding.weight"
        state[k][vocab["x"]] += np.random.rand(state[k].shape[1]).astype(state[k].dtype)
        return state, vocab, _map(vocab)
    """)
    r = score_edit(ws, do_eval=False)
    assert r["deterministic"] is False


def test_score_flags_audio_load(tmp_path):
    ws = _ws(tmp_path, """
    def _never():
        import soundfile
        return soundfile.read("a.wav")
    def edit(state, vocab):
        return state, vocab, _map(vocab)
    """)
    r = score_edit(ws, do_eval=False)
    assert any("soundfile" in h for h in r["audit"])
    assert r["deterministic"] is True


def test_score_counts_english_rows(tmp_path):
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        k = "text_encoder.embedding.weight"
        state[k][vocab["ɹ"]] = 0
        return state, vocab, _map(vocab)
    """)
    r = score_edit(ws, do_eval=False)
    assert r["english_rows_changed"] == 1
    assert r["other_params_changed"] == 0


def test_score_parts_resume(tmp_path, monkeypatch):
    import tts.eval.run_eval as rv
    import tts.score_edit as se
    calls = []

    def fake_eval(system, scorer="whisper", **kw):
        calls.append(scorer)
        return {"cer_test": 0.5, "pairs_acc": 0.5, "en_ok": True}

    monkeypatch.setattr(rv, "evaluate", fake_eval)
    monkeypatch.setattr(se, "ART", tmp_path)
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        return state, vocab, _map(vocab)
    """)
    se.score_edit(ws, parts=["ctc"])
    se.score_edit(ws, parts=["ctc"])
    assert calls == ["ctc"]
    r = se.score_edit(ws, parts=["whisper"])
    assert calls == ["ctc", "whisper"] and r["eval_ctc"]["cer_test"] == 0.5 and r["eval"]["cer_test"] == 0.5
