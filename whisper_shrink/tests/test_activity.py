import numpy as np
import pytest
import torch

from whisper_shrink import activity, data

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def fa_stats(tmp_path_factory, sw):
    return activity.collect(data.practice_items()[:4], "test_fa4", sw=sw, cache_dir=tmp_path_factory.mktemp("a"))


def test_shapes(fa_stats):
    s = fa_stats
    assert s["encoder.0.ffn.mean_act"].shape == (5120,)
    assert s["encoder.31.ffn.fire_rate"].shape == (5120,)
    assert s["decoder.0.ffn.mean_abs"].shape == (5120,)
    assert s["encoder.0.self.head.out_norm"].shape == (20,)
    assert s["decoder.3.cross.head.entropy"].shape == (20,)
    assert s["tokens.count"].shape == (51866,) and s["tokens.count"].sum() > 0
    assert np.all((s["encoder.5.ffn.fire_rate"] >= 0) & (s["encoder.5.ffn.fire_rate"] <= 1))


def test_compensation_matches_formula():
    rng = np.random.default_rng(0)
    w = torch.tensor(rng.normal(size=(1280, 5120)), dtype=torch.float16)
    stats = {"encoder.2.ffn.mean_act": rng.normal(size=5120).astype(np.float32)}
    removed = [3, 10, 4000]
    got = activity.compensation({"model.encoder.layers.2.fc2.weight": w}, stats, "encoder.2", removed)
    want = w.float().numpy()[:, removed] @ stats["encoder.2.ffn.mean_act"][removed]
    assert got.shape == (1280,) and np.allclose(got, want, atol=1e-3)


def test_farsi_and_english_differ(tmp_path, sw):
    fa = activity.collect(data.practice_items()[:10], "fa10", sw=sw, cache_dir=tmp_path)
    en = activity.collect(data.contrast_items()["en_us"][:10], "en10", sw=sw, cache_dir=tmp_path)
    diff = max(np.abs(fa[f"encoder.{i}.ffn.fire_rate"] - en[f"encoder.{i}.ffn.fire_rate"]).max() for i in range(32))
    assert diff > 0.2
