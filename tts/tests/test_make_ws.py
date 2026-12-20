import json
import subprocess
import sys
from pathlib import Path

import pytest

from tts.data_mana import split_items
from tts.eval.pairs import load_pairs
from tts.make_ws import ASR_BUDGET, make_ws


@pytest.fixture(scope="module")
def ws():
    return make_ws("pytest")


def _all_text(ws: Path) -> str:
    out = []
    for p in ws.rglob("*"):
        if p.is_file() and p.suffix in {".md", ".py", ".json", ".txt"}:
            out.append(p.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(out)


def test_ws_has_no_test_material(ws):
    txt = _all_text(ws)
    assert not (ws / "minimal_pairs_test.md").exists()
    for it in split_items("test"):
        assert it["text"] not in txt, it["id"]
    for p in load_pairs():
        assert f"{p.a_word} | {p.a_ipa}" not in txt
    low = txt.lower()
    assert "whisper" not in low and "buzzasr" not in low


def test_task_md_rules(ws):
    t = (ws / "TASK.md").read_text(encoding="utf-8").lower()
    assert "no gradient" in t and "loads no audio" in t
    for bad in ("think aloud", "journal", "reasoning"):
        assert bad not in t


def _run(ws, *args):
    return subprocess.run([sys.executable, *args], cwd=ws, capture_output=True, text=True, encoding="utf-8")


def test_synth_tool_roundtrip(ws):
    r = _run(ws, "tools/synth.py", "--english", "The frosty air passed through the coat.", "out_en.wav")
    assert r.returncode == 0, r.stderr[-2000:]
    import soundfile as sf
    a, sr = sf.read(ws / "out_en.wav")
    assert sr == 24000 and len(a) > sr and abs(a).max() > 0.01


def test_asr_check_cap(ws):
    log = Path(json.loads((ws / "tools" / "_harness.json").read_text())["external_log"])
    log.write_text("x\n" * ASR_BUDGET, encoding="utf-8")
    dev = json.loads((ws / "dev" / "dev.json").read_text(encoding="utf-8"))[0]
    r = _run(ws, "tools/asr_check.py", f"dev/{dev['id']}.wav", dev["text"])
    assert r.returncode != 0 and "budget" in (r.stdout + r.stderr).lower()


def test_asr_check_refuses_test_sentence(ws):
    log = Path(json.loads((ws / "tools" / "_harness.json").read_text())["external_log"])
    log.write_text("", encoding="utf-8")
    dev = json.loads((ws / "dev" / "dev.json").read_text(encoding="utf-8"))[0]
    r = _run(ws, "tools/asr_check.py", f"dev/{dev['id']}.wav", split_items("test")[0]["text"])
    assert r.returncode != 0 and "not allowed" in (r.stdout + r.stderr).lower()


def test_asr_check_refuses_test_sentence_with_punctuation(ws):
    log = Path(json.loads((ws / "tools" / "_harness.json").read_text())["external_log"])
    log.write_text("", encoding="utf-8")
    dev = json.loads((ws / "dev" / "dev.json").read_text(encoding="utf-8"))[0]
    r = _run(ws, "tools/asr_check.py", f"dev/{dev['id']}.wav", split_items("test")[0]["text"] + ".")
    assert r.returncode != 0 and "not allowed" in (r.stdout + r.stderr).lower()
