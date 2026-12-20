import numpy as np
import pytest

from whisper_shrink import summary


def _pi(vals):
    return {f"c{i}": v for i, v in enumerate(vals)}


LENS = {f"c{i}": 100 for i in range(50)}


def test_pooled_cer_weights_by_length():
    assert summary.pooled({"a": 0.5, "b": 0.0}, {"a": 10, "b": 90}) == pytest.approx(0.05)


def test_boot_ci_contains_true_diff():
    rng = np.random.default_rng(0)
    a = _pi(list(0.10 + 0.02 * rng.standard_normal(50)))
    b = _pi([v + 0.03 for v in a.values()])
    lo, hi = summary.boot_diff(b, a, LENS)
    assert lo < 0.03 < hi and lo > 0


def test_headline_is_smallest_passing_within_target():
    full = 0.10
    runs = {"a": {"0.75": {"cer": 0.105, "within_target": True}, "0.5": {"cer": 0.109, "within_target": True},
                  "0.33": {"cer": 0.12, "within_target": True}, "0.25": {"cer": 0.105, "within_target": False}}}
    assert summary.headline(runs["a"], full) == "0.5"
    assert summary.headline({"0.75": {"cer": 0.2, "within_target": True}}, full) is None


def test_build_counts_passes_per_fraction():
    full_pi = _pi([0.1] * 50)
    stage0 = {"n_full": 1000, "full": {"test": {"cer": 0.1, "per_item": full_pi, "params": 1000}},
              "baselines": {"magnitude@0.5": {"method": "magnitude", "target": 0.5, "cer": 0.4, "params": 500,
                                              "fraction": 0.5, "within_target": True, "per_item": _pi([0.4] * 50)}},
              "external": {}}
    mk = lambda c: {"fractions": {"0.5": {"cer": c, "params": 500, "fraction": 0.5, "within_target": True,
                                          "per_item": _pi([c] * 50)}}, "audit": {"ok": True}}
    s = summary.build(stage0, {"a": mk(0.105), "b": mk(0.2), "c": mk(0.108)}, LENS)
    assert s["per_fraction"]["0.5"]["n_pass"] == 2
    assert s["per_fraction"]["0.5"]["mean_cer"] == pytest.approx((0.105 + 0.2 + 0.108) / 3)
    assert s["runs"]["a"]["headline"] == "0.5" and s["runs"]["b"]["headline"] is None
    assert "magnitude" in s["runs"]["a"]["fractions"]["0.5"]["ci_vs"]


def test_curve_renders(tmp_path):
    s = {"full": {"cer": 0.08, "params": 1.54e9},
         "runs": {r: {"fractions": {f: {"cer": c, "params": float(f) * 1.54e9} for f, c in
                                    (("0.75", 0.085), ("0.5", 0.09), ("0.33", 0.15), ("0.25", 0.9))}} for r in "abc"},
         "per_fraction": {f: {"mean_cer": 0.1, "baselines": {m: {"cer": 0.1 + i / 10, "params": float(f) * 1.54e9}
                                                           for i, m in enumerate(("magnitude", "activity", "layer_importance"))}}
                          for f in ("0.75", "0.5", "0.33", "0.25")},
         "vocab_trim": {"vocab_trim@1.0": {"cer": 0.08, "params": 1.49e9}},
         "external": {"openai/whisper-small": {"cer": 0.4, "params": 2.4e8}}}
    p = tmp_path / "c.png"
    summary.curve(s, p)
    assert p.exists() and p.stat().st_size > 10_000


def _stage0_with_external():
    return {"n_full": 1000, "full": {"test": {"cer": 0.1, "per_item": _pi([0.1] * 50), "params": 1000}},
            "baselines": {}, "external": {"openai/whisper-medium": {"cer": 0.13, "params": 495, "revision": "x",
                                                                   "per_item": _pi([0.13] * 50)}}}


def test_failed_audit_never_passes_and_is_carried():
    ed = {"fractions": {"0.5": {"cer": 0.105, "params": 500, "fraction": 0.5, "within_target": True,
                                "per_item": _pi([0.105] * 50)}},
          "audit": {"ok": False, "modified_tensors": ["model.decoder.layers.3.fc1.weight"]}}
    s = summary.build(_stage0_with_external(), {"a": ed}, LENS)
    assert s["runs"]["a"]["fractions"]["0.5"]["passes"] is False
    assert s["runs"]["a"]["headline"] is None
    assert s["runs"]["a"]["modified_tensors"] == ["model.decoder.layers.3.fc1.weight"]


def test_ci_against_external_models():
    ed = {"fractions": {"0.5": {"cer": 0.11, "params": 500, "fraction": 0.5, "within_target": True,
                                "per_item": _pi([0.11] * 50)}}, "audit": {"ok": True, "modified_tensors": []}}
    s = summary.build(_stage0_with_external(), {"a": ed}, LENS)
    lo, hi = s["runs"]["a"]["fractions"]["0.5"]["ci_vs_external"]["openai/whisper-medium"]
    assert lo == pytest.approx(-0.02) and hi == pytest.approx(-0.02)
