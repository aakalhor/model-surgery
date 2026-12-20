import json
import re
from pathlib import Path

import pytest

from whisper_shrink import data, make_ws, measure_cli
from tts.eval.asr import _norm_fa


@pytest.fixture(scope="module")
def ws():
    if (make_ws.HERE / "editor_ws_pytest").exists():
        make_ws.remove_ws("pytest")
    w = make_ws.make_ws("pytest")
    yield w
    make_ws.remove_ws("pytest")


def test_refuses_to_overwrite(ws):
    with pytest.raises(FileExistsError):
        make_ws.make_ws("pytest")


def _texts(ws):
    for p in ws.rglob("*"):
        if p.is_file() and p.suffix in {".md", ".py", ".json", ".txt", ".jsonl", ".log", ".csv"}:
            yield p, p.read_text(encoding="utf-8", errors="ignore")


def test_ws_has_no_audio_or_refs(ws):
    assert not list(ws.rglob("*.wav")) and not list(ws.rglob("*.flac"))
    refs = [_norm_fa(x["text"]) for x in data.practice_items() + data.test_items()]
    refs = [r for r in refs if len(r) > 15]
    for p, t in _texts(ws):
        tn = _norm_fa(t)
        hit = [r for r in refs if r in tn]
        assert not hit, (p, hit[:1])


def test_measure_budget_enforced(ws, monkeypatch, tmp_path):
    log = Path(json.loads((ws / "tools" / "_harness.json").read_text())["call_log"])
    log.write_text("".join(json.dumps({"n": i}) + "\n" for i in range(59)), encoding="utf-8")
    monkeypatch.setattr(measure_cli, "_measure", lambda ws_, target, frac: {"cer": 0.1, "wer": 0.2, "params": 1,
                                                                          "fraction": 0.5, "samples": []})
    cuts = tmp_path / "c.json"
    cuts.write_text("{}", encoding="utf-8")
    assert measure_cli.main(["--ws", str(ws), str(cuts)]) == 0           # call 60
    assert measure_cli.main(["--ws", str(ws), str(cuts)]) != 0           # call 61
    assert len(log.read_text(encoding="utf-8").splitlines()) == 60


def test_call_log_outside_ws(ws):
    h = json.loads((ws / "tools" / "_harness.json").read_text())
    log = Path(h["call_log"]).resolve()
    assert ws.resolve() not in log.parents and h["budget"] == 60


def test_task_md_wording(ws):
    t = (ws / "TASK.md").read_text(encoding="utf-8")
    for w in ("reasoning", "journal", "think aloud"):
        assert w not in t.lower()
    for must in ("0.75", "0.50", "0.33", "0.25", "1.0", "60", "cuts.json", "shrink(state, config, target_fraction)",
                 "NOTES.md", "fc2.weight[:, removed] @ mean_act[removed]"):
        assert must in t, must
    assert re.search(r"full model's practice CER is \d+\.\d%", t)


def test_model_files_present_and_stats(ws):
    assert (ws / "model" / "model.safetensors").exists() and (ws / "model" / "config.json").exists()
    names = {p.name for p in (ws / "stats").glob("*.npz")}
    assert "fa_practice.npz" in names and len(names) == 6


def test_full_cer_from_stage0_without_loading(monkeypatch, tmp_path):
    from whisper_shrink import load, run

    f = tmp_path / "stage0.json"
    f.write_text(json.dumps({"full": {"practice": {"cer": 0.0655}}}), encoding="utf-8")
    monkeypatch.setattr(run, "OUT", f)
    monkeypatch.setattr(load, "load_full", lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded model")))
    assert make_ws._full_practice_cer() == pytest.approx(0.0655)


def test_no_tool_shadows_stdlib():
    import sys

    for p in (make_ws.TEMPLATE / "tools").glob("*.py"):
        assert p.stem not in sys.stdlib_module_names, p.name


def test_measure_prints_persian_on_cp1252_console(ws, monkeypatch, tmp_path):
    import io
    import sys

    log = Path(json.loads((ws / "tools" / "_harness.json").read_text())["call_log"])
    log.write_text("", encoding="utf-8")
    monkeypatch.setattr(measure_cli, "_measure", lambda ws_, target, frac: {
        "cer": 0.1, "wer": 0.2, "params": 1, "fraction": 0.5,
        "samples": [{"ref": "سلام دنیا", "hyp": "سلام", "cer": 0.5}]})
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    cuts = tmp_path / "c.json"
    cuts.write_text("{}", encoding="utf-8")
    assert measure_cli.main(["--ws", str(ws), str(cuts)]) == 0


def test_measure_tag_covers_cuts_json_and_workspace_modules(tmp_path):
    # Re-measuring shrink.py after editing cuts.json or a helper module must not return a stale cached score.
    ws = tmp_path / "w"
    ws.mkdir()
    (ws / "shrink.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "cuts.json").write_text("{}", encoding="utf-8")
    (ws / "lib.py").write_text("y = 1\n", encoding="utf-8")
    t0 = measure_cli.measure_tag(ws, str(ws / "shrink.py"), 0.5)
    (ws / "cuts.json").write_text('{"vocab": [1]}', encoding="utf-8")
    t1 = measure_cli.measure_tag(ws, str(ws / "shrink.py"), 0.5)
    (ws / "lib.py").write_text("y = 2\n", encoding="utf-8")
    t2 = measure_cli.measure_tag(ws, str(ws / "shrink.py"), 0.5)
    assert len({t0, t1, t2}) == 3
    assert measure_cli.measure_tag(ws, str(ws / "shrink.py"), 0.5) == t2
