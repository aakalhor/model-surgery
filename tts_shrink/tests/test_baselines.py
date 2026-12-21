import pytest


def test_layer_importance_budget(tmp_path, monkeypatch):
    from tts_shrink.baselines import prune
    monkeypatch.setattr(prune, "BUDGET", 35)  # 28 layers never reach 60; check the cap itself
    calls = []

    def measure(cuts):
        calls.append(cuts)
        n = sum(len(v) for v in cuts.get("drop_layers", {}).values())
        return 0.02 + 0.001 * n

    acc = prune.layer_order(None, None, measure, tmp_path / "li.json")
    assert len(calls) == 35
    assert len(acc) == len(set(acc))
    for part, n in prune.LAYER_PARTS:
        assert sum(a.startswith(part + ".") for a in acc) < n
    again = prune.layer_order(None, None, lambda c: 1 / 0, tmp_path / "li.json")
    assert again == acc


def test_palette_trim_keeps_used():
    import numpy as np
    from tts_shrink.baselines import prune
    st = {"mog.component.count": np.array([0, 3, 0, 1] + [0] * 1020, float),
          "phone_rows.count": np.array([1] * 100 + [0] * 62, float),
          "lang_rows.count": np.array([0] * 20 + [5] + [0] * 60, float)}
    config = {"layout": {"mog": {"components": list(range(1024))}, "phone_rows": list(range(162)),
                         "lang_rows": list(range(81))}}
    c = prune.palette_trim([st], config)
    assert c["mog_components"] == [1, 3] and c["phone_rows"] == list(range(100)) and c["lang_rows"] == [20]


@pytest.mark.vox
def test_methods_hit_fraction():
    from tts_shrink import activity, load, sentences as S, vox
    from tts_shrink.baselines import prune
    g, voice = vox.fixed_generator()
    stats = [activity.collect(S.practice_fa()[:4], None, g=g, voice=voice)]
    state, config = load.load_full_state(g)
    n = load.count_params(state)
    for method in ("magnitude", "activity"):
        for f in (0.5, 0.25):
            cuts = prune.cuts_for(method, f, stats, state, config)
            got = load.count_params(load.apply_cuts(state, config, cuts)[0])
            assert got <= (f + 0.01) * n and got >= (f - 0.03) * n, (method, f, got / n)
