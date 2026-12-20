import copy

import pytest
import torch

from whisper_shrink import data, decode, load

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def feats():
    a = [data.load_audio(x) for x in data.practice_items()[:2]]
    return decode.features(a)


def _clone(state, cfg):
    return dict(state), copy.deepcopy(cfg)


def test_no_cuts_matches_hf(full, feats):
    state, cfg = full
    sw = load.load_shrunk(state, cfg)
    stock = load.stock_model(state, cfg)
    with torch.no_grad():
        e1 = sw.model.model.encoder(feats).last_hidden_state
        e2 = stock.model.encoder(feats).last_hidden_state
        ids = torch.tensor([decode.prompt_ids()] * feats.shape[0], device="cuda")
        l1 = sw.logits(ids, e1)[:, -1]
        l2 = stock(encoder_outputs=(e2,), decoder_input_ids=ids).logits[:, -1]
    assert torch.allclose(e1, e2, atol=1e-3)
    assert torch.allclose(l1.float(), l2.float(), atol=1e-2)


def test_head_cut_param_delta(full):
    state, cfg = _clone(*full)
    n0 = load.count_params(state)
    kept = [h for h in range(20) if h != 3]
    s2, c2 = load.apply_cuts(state, cfg, {"heads": {"encoder.0.self": kept}})
    assert n0 - load.count_params(s2) == 4 * 64 * 1280 + 2 * 64
    assert c2["layout"]["encoder"][0]["heads"] == kept


def test_all_heads_and_all_ffn_removed_still_decodes(full, feats):
    state, cfg = _clone(*full)
    cuts = {"heads": {"encoder.0.self": [], "decoder.0.self": [], "decoder.1.cross": []},
            "ffn": {"encoder.1": [], "decoder.2": []}}
    s2, c2 = load.apply_cuts(state, cfg, cuts)
    sw = load.load_shrunk(s2, c2)
    out = decode.greedy_ids(sw, feats[:1], max_new=20)
    assert len(out) == 1 and len(out[0]) <= 20


def test_vocab_subset_maps_back(full, feats):
    state, cfg = full
    sw = load.load_shrunk(state, cfg)
    ids = decode.greedy_ids(sw, feats[:1])[0]
    text_full = decode.ids_to_text(ids)
    keep = sorted(set(ids) | set(decode.special_ids()))
    s2, c2 = load.apply_cuts(dict(state), copy.deepcopy(cfg), {"vocab": keep})
    sw2 = load.load_shrunk(s2, c2)
    assert decode.ids_to_text(decode.greedy_ids(sw2, feats[:1])[0]) == text_full
    drop = [i for i in ids if i < 50257][0]
    s3, c3 = load.apply_cuts(dict(state), copy.deepcopy(cfg), {"vocab": [k for k in keep if k != drop]})
    out = decode.greedy_ids(load.load_shrunk(s3, c3), feats[:1])[0]
    assert drop not in out and isinstance(decode.ids_to_text(out), str)


def test_dropped_decoder_layers_cache_consistent(full, feats):
    state, cfg = _clone(*full)
    s2, c2 = load.apply_cuts(state, cfg, {"drop_layers": {"decoder": [5, 17]}})
    sw = load.load_shrunk(s2, c2)
    assert len(sw.model.model.decoder.layers) == 30
    cached = decode.greedy_ids(sw, feats[:1], max_new=10)[0]
    uncached = decode.greedy_ids(sw, feats[:1], max_new=10, use_cache=False)[0]
    assert cached == uncached


def test_dropped_encoder_layers_build(full, feats):
    state, cfg = _clone(*full)
    s2, c2 = load.apply_cuts(state, cfg, {"drop_layers": {"encoder": [0, 31]}})
    sw = load.load_shrunk(s2, c2)
    assert len(sw.model.model.encoder.layers) == 30
    assert len(decode.greedy_ids(sw, feats[:1], max_new=5)) == 1
