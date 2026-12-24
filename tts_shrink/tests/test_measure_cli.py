import json

import pytest


def _ws(tmp_path, monkeypatch):
    from tts_shrink import make_ws
    monkeypatch.setattr(make_ws, "CALLS", tmp_path / "calls")
    make_ws.CALLS.mkdir()
    ws = tmp_path / "editor_ws_t2z"
    (ws / "tools").mkdir(parents=True)
    (ws / "tools" / "_harness.json").write_text(json.dumps(
        {"ws": ws.name, "target": 2, "call_log": str(make_ws.CALLS / f"{ws.name}.jsonl"), "budget": 60}))
    return ws, make_ws.CALLS / f"{ws.name}.jsonl"


def test_a_call_that_dies_mid_measure_still_counts(tmp_path, monkeypatch):
    from tts_shrink import measure_cli
    ws, log = _ws(tmp_path, monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("killed")
    monkeypatch.setattr(measure_cli, "_measure", boom)
    with pytest.raises(RuntimeError):
        measure_cli.main(["--ws", str(ws), "cuts.json"])
    assert measure_cli.count_calls(log) == 1


def test_count_calls_counts_attempts_and_legacy_lines_not_results(tmp_path):
    from tts_shrink import measure_cli
    log = tmp_path / "c.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in [{"cer": 0.1}, {"attempt": True}, {"result": True, "cer": 0.2}]))
    assert measure_cli.count_calls(log) == 2
    assert measure_cli.count_calls(tmp_path / "missing.jsonl") == 0


def test_budget_comes_from_harness_side(tmp_path, monkeypatch):
    from tts_shrink import measure_cli
    ws, log = _ws(tmp_path, monkeypatch)
    h = json.loads((ws / "tools" / "_harness.json").read_text())
    h["budget"] = 999
    (ws / "tools" / "_harness.json").write_text(json.dumps(h))
    log.write_text("{}\n" * 60)
    assert measure_cli.main(["--ws", str(ws), "cuts.json"]) == 2
