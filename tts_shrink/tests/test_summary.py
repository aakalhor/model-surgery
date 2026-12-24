from tts_shrink import summary as S


def _e(cer, spk, params, frac, ok=True):
    return {"cer": cer, "spk": spk, "params": params, "fraction": frac, "within_target": ok,
            "per_item": {"x": cer, "y": cer}, "spk_per_item": {"x": spk, "y": spk}, "rtf": 0.1, "first_audio_s": 0.1}


def test_build_counts_passes_and_picks_smallest_passing():
    full = {"cer": 0.038, "spk": 0.908, "params": 1000, "per_item": {"x": 0.038, "y": 0.038}}
    edits = {"a": {"audit": {"ok": True}, "fractions": {"0.75": _e(0.041, 0.91, 750, 0.75), "0.5": _e(0.075, 0.87, 500, 0.5)}},
             "c": {"audit": {"ok": True}, "fractions": {"0.75": _e(0.042, 0.92, 760, 0.76), "0.7": _e(0.044, 0.91, 710, 0.71)}}}
    base = {"0.75": {"activity": {"cer": 0.127, "spk": 0.85, "params": 749, "per_item": {"x": 0.127, "y": 0.127}}}}
    s = S.build(full, edits, base, lens={"x": 10, "y": 20})
    assert s["runs"]["a"]["headline"] == "0.75"
    assert s["runs"]["c"]["headline"] == "0.7"
    assert s["per_fraction"]["0.75"]["n_pass"] == 2 and s["per_fraction"]["0.5"]["n_pass"] == 0
    lo, hi = s["runs"]["a"]["fractions"]["0.75"]["ci_vs"]["activity"]
    assert hi < 0  # Fable's 0.75 is clearly below activity pruning's error


def test_failed_audit_never_passes():
    full = {"cer": 0.038, "spk": 0.908, "params": 1000, "per_item": {"x": 0.038}}
    edits = {"a": {"audit": {"ok": False}, "fractions": {"0.75": _e(0.040, 0.91, 750, 0.75)}}}
    s = S.build(full, edits, {}, lens={"x": 10})
    assert s["runs"]["a"]["headline"] is None and not s["runs"]["a"]["fractions"]["0.75"]["passes"]
