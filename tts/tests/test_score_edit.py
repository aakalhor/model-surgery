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


def test_score_counts_punctuation_rows(tmp_path):
    """English questions use the ? row (v0.19 keeps punctuation), so overwriting it is an English change."""
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        for k in ("bert.embeddings.word_embeddings.weight", "text_encoder.embedding.weight"):
            state[k][vocab["?"]] = state[k][vocab["."]]
        return state, vocab, _map(vocab)
    """)
    r = score_edit(ws, do_eval=False)
    assert r["english_rows_changed"] == 1
    assert r["english_audio_identical"] is False


def test_score_english_audio_identical_for_clean_edit(tmp_path):
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        k = "text_encoder.embedding.weight"
        state[k][vocab["ɢ"]] = 0
        return state, vocab, _map(vocab)
    """)
    r = score_edit(ws, do_eval=False)
    assert r["english_rows_changed"] == 0 and r["english_audio_identical"] is True


def test_score_cache_invalidated_when_edit_changes(tmp_path, monkeypatch):
    import tts.eval.run_eval as rv
    import tts.score_edit as se
    calls = []
    monkeypatch.setattr(rv, "evaluate", lambda system, scorer="whisper", **kw: calls.append(scorer) or
                        {"cer_test": 0.5, "pairs_acc": 0.5, "en_ok": True})
    monkeypatch.setattr(se, "ART", tmp_path)
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        return state, vocab, _map(vocab)
    """)
    se.score_edit(ws, parts=["ctc"])
    (ws / "edit.py").write_text((ws / "edit.py").read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    se.score_edit(ws, parts=["ctc"])
    assert calls == ["ctc", "ctc"]


def test_map_only_part_uses_unedited_weights(tmp_path, monkeypatch):
    """'map_only' = the editor's phoneme map on the base model with no rows edited (review I4)."""
    import numpy as np
    import tts.eval.run_eval as rv
    import tts.score_edit as se
    seen = {}

    def fake_eval(system, scorer="whisper", **kw):
        seen[system.name] = system
        return {"cer_test": 0.5, "pairs_acc": 0.5, "en_ok": True}

    monkeypatch.setattr(rv, "evaluate", fake_eval)
    monkeypatch.setattr(se, "ART", tmp_path)
    ws = _ws(tmp_path, """
    def edit(state, vocab):
        state["text_encoder.embedding.weight"][vocab["ɢ"]] = 7
        return state, vocab, _map(vocab)
    """)
    se.score_edit(ws, parts=["map_only"])
    sysm = next(iter(seen.values()))
    st = sysm.base.model_state()
    from tts.kokoro_io import load_base
    b = load_base()
    o = b.model_state()
    assert list(seen) == ["map_only"]
    assert all(np.array_equal(st[k], o[k]) for k in o)


def test_tools_intact_detects_tampering(tmp_path):
    import shutil
    from tts.score_edit import tools_intact
    ws = tmp_path / "editor_ws_s1_t"
    shutil.copytree("tts/ws_template", ws)
    assert tools_intact(ws) is True
    p = ws / "tools" / "asr_check.py"
    p.write_text(p.read_text(encoding="utf-8").replace('H["budget"]', "10**9"), encoding="utf-8")
    assert tools_intact(ws) is False


def test_asr_calls_read_from_harness_log_not_workspace(tmp_path, monkeypatch):
    import json
    import tts.make_ws as mw
    from tts.score_edit import _asr_calls
    monkeypatch.setattr(mw, "CALL_LOGS", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "t.jsonl").write_text("x\ny\n", encoding="utf-8")
    ws = tmp_path / "editor_ws_s1_t"
    (ws / "tools").mkdir(parents=True)
    fake = tmp_path / "empty.jsonl"
    fake.write_text("", encoding="utf-8")
    (ws / "tools" / "_harness.json").write_text(json.dumps({"external_log": str(fake)}), encoding="utf-8")
    assert _asr_calls(ws) == 2
