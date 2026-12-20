import copy
import json
import shutil

import numpy as np
import pytest
import torch

from whisper_shrink import activity, data, load, score_edit
from whisper_shrink.make_ws import TEMPLATE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")

GOOD = '''import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / "tools"))
from cutlib import apply_cuts

def shrink(state, config, target_fraction):
    cuts = json.loads((Path(__file__).parent / "cuts.json").read_text())
    return apply_cuts(state, config, cuts)
'''


@pytest.fixture(scope="module")
def stats(sw, tmp_path_factory):
    return activity.collect(data.practice_items()[:4], "fa4", sw=sw, cache_dir=tmp_path_factory.mktemp("st"))


def _ws(tmp_path, stats, code=GOOD, cuts=None):
    ws = tmp_path / "editor_ws_t"
    shutil.copytree(TEMPLATE, ws, ignore=shutil.ignore_patterns("__pycache__"))
    (ws / "stats").mkdir()
    np.savez(ws / "stats" / "fa_practice.npz", **stats)
    log = tmp_path / "calls.jsonl"
    log.write_text("", encoding="utf-8")
    (ws / "tools" / "_harness.json").write_text(json.dumps(
        {"repo": str(score_edit.REPO), "run": "t", "call_log": str(log), "budget": 60}), encoding="utf-8")
    (ws / "shrink.py").write_text(code, encoding="utf-8")
    (ws / "cuts.json").write_text(json.dumps(cuts or {}), encoding="utf-8")
    return ws


def test_audit_flags_lstsq(tmp_path, stats):
    ws = _ws(tmp_path, stats, code=GOOD + "\nimport numpy as np\nW = np.linalg.lstsq\n")
    a = score_edit.audit_static(ws)
    assert not a["ok"] and any("lstsq" in x for x in a["problems"])
    assert score_edit.audit_static(_ws(tmp_path / "b", stats))["ok"]


def test_audit_flags_wrong_compensation(tmp_path, stats, full):
    state, cfg = full
    removed = list(range(100))
    kept = list(range(100, 5120))
    right = score_edit.compensation(state, stats, "encoder.0", removed).tolist()
    for vec, ok in ((right, True), ([0.5] * 1280, False)):
        cuts = {"ffn": {"encoder.0": kept}, "bias_add": {"encoder.0.fc2": vec}}
        s1, c1 = load.apply_cuts(state, cfg, cuts)
        r = score_edit.audit_outputs(state, cfg, s1, c1, stats)
        assert r["ok"] is ok, r


def test_nondeterministic_shrink_fails(tmp_path, stats, full):
    code = GOOD.replace("    return apply_cuts(state, config, cuts)",
                        "    import random\n    k = sorted(random.sample(range(5120), 5000))\n"
                        "    return apply_cuts(state, config, {'ffn': {'encoder.0': k}})")
    ws = _ws(tmp_path, stats, code=code)
    with pytest.raises(score_edit.Nondeterministic):
        score_edit.run_shrink(ws, 0.5, full=full)


def test_over_target_flagged_not_rejected(tmp_path, stats, full, monkeypatch):
    from whisper_shrink import eval as ev

    monkeypatch.setattr(ev, "OUT", tmp_path / "scores")
    monkeypatch.setattr(score_edit, "ART", tmp_path / "art")
    ws = _ws(tmp_path, stats)
    r = score_edit.score(ws, fractions=[0.5], items=data.practice_items()[:2], full=full)
    e = r["fractions"]["0.5"]
    assert e["within_target"] is False and e["fraction"] == pytest.approx(1.0) and "cer" in e
    assert r["audit"]["ok"]


def test_run_shrink_keeps_one_output_at_a_time(tmp_path, stats, full):
    # A second full-size output on the GPU next to the first pushed an 8 GB card into shared
    # system memory and made scoring crawl: the determinism check must hash and drop run 1 first.
    code = GOOD.replace("    return apply_cuts(state, config, cuts)",
                        "    import gc, sys, types, weakref\n"
                        "    t = sys.modules.setdefault('_live_tracker', types.SimpleNamespace(live=[]))\n"
                        "    gc.collect()\n"
                        "    alive = sum(1 for r in t.live if r() is not None)\n"
                        "    if alive:\n"
                        "        raise RuntimeError(f'{alive} earlier output(s) still alive')\n"
                        "    class D(dict):\n"
                        "        pass\n"
                        "    d = D(state)\n"
                        "    t.live.append(weakref.ref(d))\n"
                        "    return d, config")
    ws = _ws(tmp_path, stats, code=code)
    s1, _ = score_edit.run_shrink(ws, 0.5, full=full)
    assert len(s1) == len(full[0])


def test_score_frees_gpu_cache_between_audit_and_decoding(tmp_path, stats, full, monkeypatch):
    # The audit's reference copy stayed in PyTorch's cache, pushing the 8 GB card into shared
    # memory: decoding ran ~10x slower. The cache must be released before any clip is decoded.
    from whisper_shrink import eval as ev
    calls = []
    real_audit = score_edit.audit_outputs
    monkeypatch.setattr(score_edit, "audit_outputs", lambda *a: calls.append("audit") or real_audit(*a))
    real_empty = torch.cuda.empty_cache
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty") or real_empty())
    monkeypatch.setattr(ev, "score_set", lambda sw, items, name, **k: calls.append("decode") or
                        {"cer": 0.0, "wer": 0.0, "n": 0, "per_item": {}, "hyp": {}})
    monkeypatch.setattr(score_edit, "ART", tmp_path / "art")
    ws = _ws(tmp_path, stats)
    score_edit.score(ws, fractions=[0.75], items=data.practice_items()[:2], full=full)
    i = calls.index("audit")
    assert "empty" in calls[i:calls.index("decode")], calls


def test_score_resumes_from_cache_with_persian_text(tmp_path, stats, full, monkeypatch):
    # The per-run cache holds Persian transcripts; resuming must read it as UTF-8, not the console code page.
    from whisper_shrink import eval as ev
    monkeypatch.setattr(ev, "score_set", lambda sw, items, name, **k:
                        {"cer": 0.0, "wer": 0.0, "n": 1, "per_item": {"x": 0.0}, "hyp": {"x": "سلام دنیا"}})
    monkeypatch.setattr(score_edit, "ART", tmp_path / "art")
    ws = _ws(tmp_path, stats)
    items = data.practice_items()[:2]
    score_edit.score(ws, fractions=[0.75], items=items, full=full)
    r = score_edit.score(ws, fractions=[0.75, 0.5], items=items, full=full)
    assert r["fractions"]["0.75"]["hyp"]["x"] == "سلام دنیا"


def test_audit_allows_path_resolve_but_flags_solve(tmp_path, stats):
    # `Path(__file__).resolve()` is not a solver; `np.linalg.solve(` and a bare `solve(` are.
    ok = _ws(tmp_path / "a", stats, code="from pathlib import Path\nHERE = Path(__file__).resolve().parent\n" + GOOD)
    assert score_edit.audit_static(ok)["ok"], score_edit.audit_static(ok)["problems"]
    for bad in ("import numpy as np\nx = np.linalg.solve(a, b)\n", "from numpy.linalg import solve\nx = solve(a, b)\n"):
        ws = _ws(tmp_path / str(abs(hash(bad))), stats, code=GOOD + bad)
        assert not score_edit.audit_static(ws)["ok"]


def _fake_scoring(monkeypatch, tmp_path, calls=None):
    from whisper_shrink import eval as ev
    monkeypatch.setattr(ev, "score_set", lambda sw, items, name, **k: (calls.append(name) if calls is not None else None)
                        or {"cer": 0.0, "wer": 0.0, "n": 0, "per_item": {}, "hyp": {}})
    monkeypatch.setattr(score_edit, "ART", tmp_path / "art")


def test_audit_uses_harness_stats_not_workspace_copy(tmp_path, stats, full, monkeypatch):
    # An editor who edits its own stats file must not be able to make a fitted bias pass as ffn_mean.
    from whisper_shrink import activity as act
    state, cfg = full
    fake = dict(stats)
    fake["encoder.3.ffn.mean_act"] = stats["encoder.3.ffn.mean_act"] * 3 + 1
    removed = list(range(100))
    cuts = {"ffn": {"encoder.3": list(range(100, 5120))},
            "bias_add": {"encoder.3.fc2": act.compensation(state, fake, "encoder.3", removed).tolist()}}
    ws = _ws(tmp_path, fake, cuts=cuts)
    monkeypatch.setattr(act, "collect", lambda *a, **k: stats)
    _fake_scoring(monkeypatch, tmp_path)
    r = score_edit.score(ws, fractions=[0.75], items=data.practice_items()[:2], full=full)
    assert not r["audit"]["ok"], r["audit"]


def test_cached_fraction_is_reaudited_without_rescoring(tmp_path, stats, full, monkeypatch):
    from whisper_shrink import activity as act
    monkeypatch.setattr(act, "collect", lambda *a, **k: stats)
    calls = []
    _fake_scoring(monkeypatch, tmp_path, calls)
    ws = _ws(tmp_path, stats)
    items = data.practice_items()[:2]
    score_edit.score(ws, fractions=[0.75], items=items, full=full)
    cache = tmp_path / "art" / "edit_t.json"
    d = json.loads(cache.read_text(encoding="utf-8"))
    d["fractions"]["0.75"].pop("audit_v", None)
    d["fractions"]["0.75"]["audit"] = {"ok": False, "problems": ["stale"], "modified_tensors": []}
    cache.write_text(json.dumps(d), encoding="utf-8")
    r = score_edit.score(ws, fractions=[0.75], items=items, full=full)
    assert len(calls) == 1 and r["fractions"]["0.75"]["audit"]["ok"] and r["audit"]["ok"]


@pytest.mark.parametrize("script", ["from whisper_shrink import eval as ev\n", "import soundfile\n",
                                    "from whisper_shrink.data import load_audio\n"])
def test_scripts_touching_harness_or_audio_fail(tmp_path, stats, script):
    ws = _ws(tmp_path, stats)
    (ws / "probe.py").write_text(script, encoding="utf-8")
    assert not score_edit.audit_static(ws)["ok"]


def test_shrink_reading_another_file_fails(tmp_path, stats):
    code = GOOD + "\nX = (Path(__file__).parent / 'fit.npy').read_bytes()\n"
    assert not score_edit.audit_static(_ws(tmp_path, stats, code=code))["ok"]


def test_changed_config_fails_audit(tmp_path, stats, full):
    state, cfg = full
    s1, c1 = load.apply_cuts(state, copy.deepcopy(cfg), {})
    c1["activation_function"] = "relu"
    a = score_edit.audit_outputs(state, cfg, s1, c1, stats)
    assert not a["ok"] and any("config" in p for p in a["problems"])
