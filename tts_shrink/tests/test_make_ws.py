import json
import re

import numpy as np
import pytest


@pytest.fixture
def env(tmp_path, monkeypatch):
    from tts_shrink import make_ws as M
    data = tmp_path / "data"
    (data / "stats").mkdir(parents=True)
    fixed = data / "fixed_state.safetensors"
    fixed.write_bytes(b"x" * 64)
    (data / "fixed_layout.json").write_text(json.dumps({"layout": {}}))
    for n in ("practice_fa", "contrast_en_us", "contrast_tr_tr", "contrast_hi_in", "cs_practice"):
        np.savez(data / "stats" / f"{n}.npz", a=np.zeros(3))
    monkeypatch.setattr(M, "WS_ROOT", tmp_path / "ws")
    monkeypatch.setattr(M, "FIXED", fixed)
    monkeypatch.setattr(M, "LAYOUT", data / "fixed_layout.json")
    monkeypatch.setattr(M, "STATS", data / "stats")
    monkeypatch.setattr(M, "CALLS", tmp_path / "calls")
    monkeypatch.setattr(M, "_full_numbers", lambda target: {"cer": 0.017, "spk": 0.91, "en_rate": 0.8})
    (tmp_path / "ws").mkdir()
    return M, tmp_path


def _all_texts():
    from tts_shrink import sentences as S
    from tts_shrink.paths import REPO
    t = [s["text"] for s in S.test_fa() + S.practice_fa()]
    t += [s["text"] for v in S.contrast().values() for s in v]
    t += [s["text"] for s in json.loads((REPO / "tts_shrink/data/code_switch.json").read_text(encoding="utf-8"))["sentences"]]
    return t


def test_ws_has_no_audio_or_text(env):
    M, _ = env
    ws = M.make_ws("a", 1)
    files = [p for p in ws.rglob("*") if p.is_file()]
    assert not [p for p in files if p.suffix.lower() in (".wav", ".flac", ".mp3", ".pt")]
    blob = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in files if p.suffix in (".md", ".py", ".json"))
    texts = _all_texts()
    assert len(texts) > 300
    assert not [t for t in texts if t in blob]
    assert (ws / "stats" / "cs_practice.npz").exists() and (ws / "model" / "fixed_state.safetensors").exists()


def test_t1_without_checked_sentences_has_no_cs_stats(env):
    M, tmp = env
    (tmp / "data" / "stats" / "cs_practice.npz").unlink()
    with pytest.raises(FileNotFoundError):
        M.make_ws("a", 1)


def test_call_log_outside_ws(env):
    M, _ = env
    ws = M.make_ws("a", 1)
    h = json.loads((ws / "tools" / "_harness.json").read_text())
    assert ws.resolve() not in __import__("pathlib").Path(h["call_log"]).resolve().parents
    assert h["budget"] == 60 and h["target"] == 1


def test_task_md_wording(env):
    M, _ = env
    ws = M.make_ws("x", 1)
    if True:
        t = (ws / "TASK.md").read_text(encoding="utf-8")
        assert not re.search(r"reasoning|journal|think aloud", t, re.I)
        for must in ("0.75", "0.50", "0.33", "0.25", "60", "cuts.json", "NOTES.md", "shrink.py", "1.7%", "English"):
            assert must in t, must
        assert "{" not in re.sub(r"```.*?```", "", t, flags=re.S)  # every placeholder filled


def test_t2_has_prior_notes(env):
    M, tmp = env
    with pytest.raises(FileNotFoundError):
        M.make_ws("a", 2)  # Target 1 runs not finished
    for r in "abc":
        d = M.WS_ROOT / f"editor_ws_t1{r}"
        d.mkdir()
        (d / "NOTES.md").write_text(f"notes {r}")
    ws = M.make_ws("a", 2)
    assert sorted(p.name for p in (ws / "prior").iterdir()) == ["t1a_NOTES.md", "t1b_NOTES.md", "t1c_NOTES.md"]
    t = (ws / "TASK.md").read_text(encoding="utf-8")
    assert "prior/" in t and "pure Farsi" in t and "{" not in re.sub(r"```.*?```", "", t, flags=re.S)
    assert not re.search(r"reasoning|journal|think aloud", t, re.I)
    assert not (ws / "stats" / "cs_practice.npz").exists()


def test_measure_budget_enforced(env, monkeypatch, capsys):
    M, _ = env
    from tts_shrink import measure_cli
    ws = M.make_ws("a", 1)
    (ws / "c.json").write_text("{}")
    monkeypatch.setattr(measure_cli, "_measure", lambda ws_, target, frac, h: {
        "cer": 0.02, "spk": 0.9, "en_rate": 0.8, "params": 10, "fraction": 0.5, "samples": [], "hash": "h"})
    codes = [measure_cli.main(["--ws", str(ws), str(ws / "c.json")]) for _ in range(61)]
    assert codes[:60] == [0] * 60 and codes[60] != 0


def test_fixed_state_roundtrip(tmp_path):
    import torch
    from tts_shrink import load
    st = {"a.weight": torch.randn(4, 3, dtype=torch.bfloat16), "m": torch.arange(6, dtype=torch.int32)}
    cfg = {"layout": {"x": [1, 2]}}
    load.save_fixed_state(st, cfg, tmp_path / "s.safetensors", tmp_path / "l.json")
    s2, c2 = load.load_fixed_state(tmp_path / "s.safetensors", tmp_path / "l.json")
    assert c2 == cfg and all(torch.equal(st[k], s2[k]) for k in st)


def test_t2_without_prior(env):
    M, _ = env
    ws = M.make_ws("a", 2, prior=False)
    assert not (ws / "prior").exists()
    t = (ws / "TASK.md").read_text(encoding="utf-8")
    assert "prior/" not in t and "pure Farsi" in t
    assert "{" not in re.sub(r"```.*?```", "", t, flags=re.S)
