import copy

import pytest
import torch

from whisper_shrink import activity, data, decode, load
from whisper_shrink.baselines import prune

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def stats(tmp_path_factory, sw):
    return activity.collect(data.practice_items()[:4], "fa4", sw=sw, cache_dir=tmp_path_factory.mktemp("s"))


@pytest.mark.parametrize("method", ["magnitude", "activity"])
@pytest.mark.parametrize("fraction", [0.5, 0.25])
def test_each_method_hits_fraction(full, stats, method, fraction):
    state, cfg = full
    n0 = load.count_params(state)
    cuts = prune.cuts_for(method, fraction, stats, state=state, cfg=cfg)
    s2, _ = load.apply_cuts(state, copy.deepcopy(cfg), cuts)
    r = load.count_params(s2) / n0
    assert fraction - 0.01 <= r <= fraction + 0.01, r


def test_vocab_trim_keeps_specials(full, stats):
    state, cfg = full
    cuts = prune.cuts_for("vocab_trim", 1.0, stats, state=state, cfg=cfg)
    v = set(cuts["vocab"])
    assert set(decode.special_ids()) <= v and set(decode.prompt_ids()) <= v
    assert set(int(i) for i in stats["tokens.count"].nonzero()[0]) <= v
    assert len(v) < 51866


def test_layer_importance_uses_64_measurements(full, stats, tmp_path, monkeypatch):
    state, cfg = full
    calls = []
    monkeypatch.setattr(prune, "_practice_cer", lambda s, c, name: (calls.append(name), 0.1 + 0.001 * len(calls))[1])
    monkeypatch.setattr(prune, "LI_CACHE", tmp_path / "li.json")
    cuts = prune.cuts_for("layer_importance", 0.5, stats, state=state, cfg=cfg)
    assert len(calls) == 64 and len(set(calls)) == 64
    s2, _ = load.apply_cuts(state, copy.deepcopy(cfg), cuts)
    assert abs(load.count_params(s2) / load.count_params(state) - 0.5) <= 0.01
    prune.cuts_for("layer_importance", 0.25, stats, state=state, cfg=cfg)
    assert len(calls) == 64  # cached


def test_external_base_scores_with_own_tokenizer(tmp_path, monkeypatch):
    from huggingface_hub import HfApi

    from whisper_shrink import eval as ev
    from whisper_shrink.baselines import external

    monkeypatch.setattr(ev, "OUT", tmp_path)
    rev = HfApi().model_info("openai/whisper-base").sha
    r = external.score("openai/whisper-base", rev, items=data.practice_items()[:3])
    assert r["n"] == 3 and 70e6 < r["params"] < 80e6 and r["cer"] < 1.5
    assert any(any("\u0600" <= c <= "\u06ff" for c in h) for h in r["hyp"].values())
    assert not (external.ROOT / "external" / "whisper-base").exists()


@pytest.mark.parametrize("fraction", [0.66, 0.5])
def test_activity_comp_gets_the_editors_free_tools(full, stats, fraction):
    # The fair baseline: activity ranking plus the same vocabulary cut and ffn_mean bias formula the editors had.
    state, cfg = full
    n0 = load.count_params(state)
    cuts = prune.cuts_for("activity_comp", fraction, stats, state=state, cfg=cfg)
    assert cuts["vocab"] == prune.cuts_for("vocab_trim", 1.0, stats, state=state, cfg=cfg)["vocab"]
    assert cuts["ffn"] and set(cuts["bias_add"]) == {f"{k}.fc2" for k in cuts["ffn"]}
    for k, kept in cuts["ffn"].items():
        removed = sorted(set(range(cfg["encoder_ffn_dim"])) - set(kept))
        assert (cuts["bias_add"][f"{k}.fc2"] == activity.compensation(state, stats, k, removed)).all()
    s2, _ = load.apply_cuts(state, copy.deepcopy(cfg), cuts)
    r = load.count_params(s2) / n0
    assert fraction - 0.01 <= r <= fraction + 0.01, r
