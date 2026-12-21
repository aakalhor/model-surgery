import gc

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.vox


@pytest.fixture(scope="module")
def two():
    from tts_shrink import sentences as S
    return S.practice_fa()[:2]


def _fresh():
    from tts_shrink import vox
    gc.collect()
    torch.cuda.empty_cache()
    g = vox.build_generator()
    voice = vox.make_voice(g)
    vox.strip_fixed_voice(g, voice)
    return g, voice


def _say(g, voice, sents, cap=20.0):
    from tts_shrink import vox
    return [vox.speak(g, s["text"], seed=1000 + i, voice=voice, cap_s=cap)[0] for i, s in enumerate(sents)]


def _cut_system(cuts):
    from tts_shrink import load
    g, voice = _fresh()
    state, config = load.load_full_state(g)
    state, config = load.apply_cuts(state, config, cuts)
    load.install(g, state, config)
    return g, voice, state


@pytest.fixture(scope="module")
def reference(two):
    g, voice = _fresh()
    ref = _say(g, voice, two)
    del g
    return ref


def test_no_cuts_identical(two, reference):
    from tts_shrink import load, vox
    g, voice, state = _cut_system({})
    assert load.count_params(state) == vox.count_system(g)
    out = _say(g, voice, two)
    for a, b in zip(reference, out):
        assert a.shape == b.shape and np.array_equal(a, b)


def test_query_head_param_delta():
    from tts_shrink import load
    g, _ = _fresh()
    state, config = load.load_full_state(g)
    keep = [h for h in range(16) if h != 5]
    s2, c2 = load.apply_cuts(state, config, {"q": {"temp_former.0": keep}})
    assert load.count_params(state) - load.count_params(s2) == 2 * 64 * 1024  # temp_former head_dim 64
    assert c2["layout"]["temp_former"][0]["q"] == keep


def test_all_heads_all_units_removed_still_generates(two):
    cuts = {"kv": {"temp_former.0": [], "phone_former.0": [], "dep_former.0": []},
            "q": {"temp_former.0": [], "phone_former.0": [], "dep_former.0": []},
            "heads": {"mimi_tr.0": []},
            "mlp": {"temp_former.1": [], "phone_former.1": [], "dep_former.1": [], "mimi_tr.1": [], "mog.trunk.0": []}}
    g, voice, _ = _cut_system(cuts)
    a = _say(g, voice, two[:1])[0]
    assert len(a) > 0.5 * 24000 and np.isfinite(a).all()


def test_component_cut_samples_kept_only(two):
    from tts_shrink import load
    kept = list(range(3, 1024, 7))[:100]
    g, voice = _fresh()
    full, config = load.load_full_state(g)
    del g
    g, voice, _ = _cut_system({"mog_components": kept})
    head = g.model.mog_head
    assert head.num_components == 100 and head.proj_logits.out_features == 100
    # local component j is original component kept[j]
    dev, dt = head.proj_mus.weight.device, head.proj_mus.weight.dtype
    h = torch.randn(5, 1024, device=dev, dtype=dt)
    R = 64
    for j in (0, 41, 99):
        idx = torch.full((5,), j, device=dev, dtype=torch.long)
        zero = torch.zeros(5, 1, device=dev, dtype=dt)
        mu0 = torch.zeros(5, 256, device=dev, dtype=dt)
        got = head._component_mean(h, idx, mu0, zero)
        c = kept[j]
        pm = full["mog_head.proj_mus.weight"][c * R:(c + 1) * R].to(dev, dt)
        lm = full["mog_head.low_mat"][c].to(dev, dt)
        want = (lm @ (pm @ h.T)).T
        assert torch.allclose(got.float(), want.float(), atol=1e-2, rtol=1e-2)
    a = _say(g, voice, two[:1])[0]
    assert len(a) > 0.5 * 24000 and np.isfinite(a).all()


def test_layer_drop_caches_consistent(two):
    g, voice, _ = _cut_system({"drop_layers": {"temp_former": [3, 7], "mimi_tr": [2]}})
    assert len(g.model.temp_former.layers) == 10
    assert len(g.mimi.decoder_transformer.transformer.layers) == 7
    for layer in g.model.temp_former.layers:
        assert layer.attn.kv_cache.k_cache.shape[1] == layer.attn.num_heads
    a1 = _say(g, voice, two[:1])[0]
    a2 = _say(g, voice, two[:1])[0]
    assert np.array_equal(a1, a2)  # caches reset between utterances
    assert len(a1) > 0.5 * 24000


def test_bias_add_changes_output(two):
    from tts_shrink import load
    torch.manual_seed(0)
    vec = (0.5 * torch.randn(1024)).tolist()
    g, voice, state = _cut_system({"bias_add": {"temp_former.3": vec}})
    assert "temp_former.layers.3.mlp.w2.bias" in state
    assert g.model.temp_former.layers[3].mlp.w2.bias is not None
    b = _say(g, voice, two[:1])[0]
    del g
    g0, voice0 = _fresh()
    a = _say(g0, voice0, two[:1])[0]
    assert a.shape != b.shape or not np.array_equal(a, b)
