import json
import shutil

import numpy as np
import pytest


@pytest.fixture(scope="module")
def full():
    from tts_shrink import load
    from tts_shrink.paths import DATA
    return load.load_fixed_state(DATA / "fixed_state.safetensors", DATA / "fixed_layout.json")


@pytest.fixture(autouse=True)
def _calls_dir(tmp_path, monkeypatch):
    from tts_shrink import make_ws
    monkeypatch.setattr(make_ws, "CALLS", tmp_path / "calls")


def _ws(tmp_path, shrink_src, cuts=None, target=1):
    from tts_shrink import make_ws
    from tts_shrink.make_ws import TEMPLATE
    ws = tmp_path / "editor_ws_t1z"
    shutil.copytree(TEMPLATE, ws)
    (ws / "shrink.py").write_text(shrink_src, encoding="utf-8")
    (ws / "cuts.json").write_text(json.dumps(cuts or {}), encoding="utf-8")
    (ws / "NOTES.md").write_text("notes")
    make_ws.CALLS.mkdir(parents=True, exist_ok=True)
    log = make_ws.CALLS / f"{ws.name}.jsonl"
    log.write_text("")
    (ws / "tools" / "_harness.json").write_text(json.dumps(
        {"repo": "x", "ws": ws.name, "run": "z", "target": target, "call_log": str(log), "budget": 60}))
    return ws


PLAIN = '''import json
from pathlib import Path
from tools import cutlib

def shrink(state, config, target_fraction):
    cuts = json.loads((Path(__file__).parent / "cuts.json").read_text())
    return cutlib.apply_cuts(state, config, cuts)
'''


def test_audit_flags_lstsq(tmp_path):
    from tts_shrink import score_edit
    ws = _ws(tmp_path, PLAIN + "\nimport torch\nX = torch.linalg.lstsq\n")
    (ws / "probe.py").write_text("from tts_shrink import eval\n")
    a = score_edit.audit_static(ws)
    assert not a["ok"]
    assert any("lstsq" in p for p in a["problems"]) and any("harness" in p for p in a["problems"])
    ok = score_edit.audit_static(_ws(tmp_path / "b", PLAIN))
    assert ok["ok"], ok["problems"]


def test_audit_flags_changed_tool(tmp_path):
    from tts_shrink import score_edit
    ws = _ws(tmp_path, PLAIN)
    (ws / "tools" / "measure.py").write_text("print(1)")
    assert any("measure.py" in p for p in score_edit.audit_static(ws)["problems"])


def test_audit_flags_wrong_compensation(full):
    import torch
    from tts_shrink import activity, load, score_edit
    state, cfg = full
    rng = np.random.default_rng(0)
    stats = {"temp_former.4.mlp.mean_act": rng.normal(size=4096).astype(np.float32)}
    kept = list(range(0, 4096, 2))
    removed = sorted(set(range(4096)) - set(kept))
    comp = activity.compensation(state, stats, "temp_former.4", removed)
    base = {"mlp": {"temp_former.4": kept}, "drop_layers": {"temp_former": [9]}}
    good = dict(base, bias_add={"temp_former.4": comp.tolist()})
    bad = dict(base, bias_add={"temp_former.4": (1.5 * comp).tolist()})
    s1, c1 = load.apply_cuts(state, cfg, good)
    a = score_edit.audit_outputs(state, cfg, s1, c1, stats)
    assert a["ok"], a["problems"]
    assert a["modified_tensors"] == []
    s2, c2 = load.apply_cuts(state, cfg, bad)
    a2 = score_edit.audit_outputs(state, cfg, s2, c2, stats)
    assert not a2["ok"] and any("compensation" in p for p in a2["problems"])
    s3 = dict(s1)
    k = "temp_former.layers.0.attn.q_proj.weight"
    s3[k] = s3[k] * 1.01
    a3 = score_edit.audit_outputs(state, cfg, s3, c1, stats)
    assert a3["ok"] and a3["modified_tensors"] == [k]


def test_nondeterministic_fails(tmp_path, full):
    from tts_shrink import score_edit
    src = PLAIN.replace("    return cutlib.apply_cuts(state, config, cuts)",
                        "    import random\n    keep = sorted(random.sample(range(4096), 2048))\n"
                        "    return cutlib.apply_cuts(state, config, {'mlp': {'dep_former.0': keep}})")
    with pytest.raises(score_edit.Nondeterministic):
        score_edit.run_shrink(_ws(tmp_path, src), 0.5, full=full)
    s, c = score_edit.run_shrink(_ws(tmp_path / "b", PLAIN, {"drop_layers": {"dep_former": [1]}}), 0.5, full=full)
    assert len(c["layout"]["dep_former"]) == 1


def test_over_target_flagged_not_rejected(tmp_path, full, monkeypatch):
    from tts_shrink import eval as ev, score_edit
    ws = _ws(tmp_path, PLAIN, {"drop_layers": {"dep_former": [1]}}, target=2)
    calls = []

    def fake_eval(system, set_name, cuts=None, draws=(0,), keep=False):
        calls.append((system, set_name, cuts))
        return {"cer": 0.02 if system == "full" else 0.025, "spk": 0.9, "params": 7, "per_item": {0: {}},
                "spk_per_item": {0: {}}, "rtf": 0.4, "first_audio_s": 0.2, "peak_mem_mb": 1.0, "n_capped": 0,
                **({"en_rate": 0.4} if set_name == "cs_test" else {})}

    monkeypatch.setattr(ev, "evaluate", fake_eval)
    monkeypatch.setattr(score_edit, "ART", tmp_path / "art")
    monkeypatch.setattr(score_edit, "_harness_stats", lambda: {})
    r = score_edit.score(ws, fractions=[0.5], full=full)
    f = r["fractions"]["0.5"]
    assert f["within_target"] is False and f["fraction"] > 0.9
    assert f["cer"] == 0.025 and f["pass_cer"] is True and f["passes"] is False
    assert ("edit_" + ws.name, "test_fa", ("shrink", ws / "shrink.py", 0.5)) in calls
    again = score_edit.score(ws, fractions=[0.5], full=full)
    assert again == r and len([c for c in calls if c[0] != "full"]) == 2  # test_fa + cs_test once each, then cached by the edit hash


def test_sets_report_english_for_every_target():
    from tts_shrink import score_edit as S
    assert S.score_sets(1) == ["test_fa", "cs_test"]
    assert S.score_sets(2) == ["test_fa", "cs_test"]
    assert "pass_en" not in S._passes({"cer": 0.03, "spk": 0.9, "en_rate": 0.1}, {"cer": 0.03, "spk": 0.9, "en_rate": 0.4}, 2)


def test_audit_flags_tampered_harness_file(tmp_path):
    """Budget and call log come from the harness side; an edited _harness.json fails the audit."""
    from tts_shrink import score_edit
    ws = _ws(tmp_path, PLAIN)
    h = json.loads((ws / "tools" / "_harness.json").read_text())
    h["budget"], h["call_log"] = 999, str(tmp_path / "elsewhere.jsonl")
    (ws / "tools" / "_harness.json").write_text(json.dumps(h))
    a = score_edit.audit_static(ws)
    assert any("_harness.json" in p for p in a["problems"])


def test_audit_counts_calls_from_harness_side_log(tmp_path):
    from tts_shrink import make_ws, score_edit
    ws = _ws(tmp_path, PLAIN)
    (make_ws.CALLS / f"{ws.name}.jsonl").write_text("{}\n" * 61)
    a = score_edit.audit_static(ws)
    assert a["measure_calls"] == 61 and any("61 calls" in p for p in a["problems"])


def test_audit_flags_extra_file_in_tools(tmp_path):
    from tts_shrink import score_edit
    ws = _ws(tmp_path, PLAIN)
    (ws / "tools" / "helper.py").write_text("x = 1\n")
    assert any("tools/helper.py" in p for p in score_edit.audit_static(ws)["problems"])


def test_audit_scans_modules_shrink_imports(tmp_path):
    from tts_shrink import score_edit
    ws = _ws(tmp_path, "import mylib\n" + PLAIN)
    (ws / "mylib.py").write_text("import numpy as np\nW = np.load('secret.npy')\n")
    assert any(p.startswith("mylib.py") and "np.load" in p for p in score_edit.audit_static(ws)["problems"])


@pytest.mark.parametrize("src", ["P = '../tts_shrink/out/scores'\n", "P = 'tts_shrink/artifacts/x.json'\n",
                                 "P = 'out/scores/full.json'\n"])
def test_audit_flags_paths_to_harness_outputs(tmp_path, src):
    from tts_shrink import score_edit
    ws = _ws(tmp_path, PLAIN)
    (ws / "probe.py").write_text(src)
    assert any("harness" in p for p in score_edit.audit_static(ws)["problems"])
