def test_floor_decision():
    from tts_shrink.run import floor_decision
    one = floor_decision({"cer": [0.020, 0.022, 0.024], "spk": [0.90, 0.91, 0.905]})
    assert one["two_draws"] is False
    two = floor_decision({"cer": [0.020, 0.030, 0.024], "spk": [0.90, 0.91, 0.905]})
    assert two["two_draws"] is True and abs(two["gaps"]["cer"] - 0.010) < 1e-9
    assert floor_decision({"en_rate": [0.8, 0.9, 0.85], "spk": [0.9, 0.9, 0.9]})["two_draws"] is True


def test_cut_models_need_the_full_models_cap(tmp_path, monkeypatch):
    """Without the full model's durations a cut model would run uncapped: refuse instead."""
    import pytest
    from tts_shrink import eval as ev
    monkeypatch.setattr(ev, "SCORES", tmp_path)
    with pytest.raises(RuntimeError, match="full model"):
        ev._cap_file("test_fa", 0, required=True)
