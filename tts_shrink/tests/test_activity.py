import numpy as np
import pytest
import torch

pytestmark = pytest.mark.vox


@pytest.fixture(scope="module")
def sys_():
    from tts_shrink import vox
    return vox.fixed_generator()


def test_compensation_formula():
    from tts_shrink import activity
    torch.manual_seed(0)
    W = torch.randn(1024, 4096)
    state = {"temp_former.layers.3.mlp.w2.weight": W}
    mean_act = np.random.default_rng(0).normal(size=4096).astype(np.float32)
    stats = {"temp_former.3.mlp.mean_act": mean_act}
    rem = [5, 17, 4000]
    got = activity.compensation(state, stats, "temp_former.3", rem)
    want = (W[:, rem].double() @ torch.tensor(mean_act[rem]).double()).numpy()
    assert got.shape == (1024,) and np.allclose(got, want, atol=1e-4)
    assert activity.FORMULAS == {"mlp_mean": activity.compensation}


def test_shapes(sys_):
    from tts_shrink import activity, sentences as S
    g, voice = sys_
    st = activity.collect(S.practice_fa()[:4], None, g=g, voice=voice, lang="fa")
    assert st["temp_former.0.mlp.mean_act"].shape == (4096,)
    assert st["phone_former.5.mlp.fire_rate"].shape == (4096,)
    assert st["mimi_tr.7.mlp.mean_abs"].shape == (2048,)
    assert st["mog.trunk.2.mlp.std"].shape == (4096,)
    assert st["temp_former.11.head.out_norm"].shape == (16,)
    assert st["phone_former.0.head.out_norm"].shape == (8,)
    assert st["mimi_tr.0.head.out_norm"].shape == (8,)
    assert st["mog.component.count"].shape == (1024,)
    assert st["phone_rows.count"].shape == (162,) and st["lang_rows.count"].shape == (81,)
    assert st["n_speech_frames"] > 0
    assert st["mog.component.count"].sum() == st["n_mog_rows"]


def test_farsi_vs_english_differ(sys_):
    from tts_shrink import activity, sentences as S
    g, voice = sys_
    fa = activity.collect(S.practice_fa()[:10], None, g=g, voice=voice, lang="fa")
    en = activity.collect(S.contrast()["en_us"][:10], None, g=g, voice=voice, lang="en")
    diff = max(np.abs(fa[f"phone_former.{i}.mlp.fire_rate"] - en[f"phone_former.{i}.mlp.fire_rate"]).max() for i in range(6))
    assert diff > 0.2


def test_resume_from_checkpoint_matches(sys_, tmp_path, monkeypatch):
    from tts_shrink import activity, sentences as S
    g, voice = sys_
    monkeypatch.setattr(activity, "STATS", tmp_path)
    monkeypatch.setattr(activity, "CHECKPOINT_EVERY", 2)
    sents = S.practice_fa()[:3]
    whole = activity.collect(sents, None, g=g, voice=voice)
    orig = activity._Acc.settle
    calls = {"n": 0}

    def boom(self, keep):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return orig(self, keep)
    monkeypatch.setattr(activity._Acc, "settle", boom)
    with pytest.raises(KeyboardInterrupt):
        activity.collect(sents, "r", g=g, voice=voice)
    assert (tmp_path / "_parts" / "r.npz").exists()
    monkeypatch.setattr(activity._Acc, "settle", orig)
    resumed = activity.collect(sents, "r", g=g, voice=voice)
    assert not (tmp_path / "_parts" / "r.npz").exists()
    for k in ("temp_former.3.mlp.mean_act", "phone_rows.count", "mog.component.count", "n_speech_frames"):
        assert np.allclose(whole[k], resumed[k], rtol=1e-4, atol=1e-6), k
