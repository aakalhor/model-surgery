import copy

import pytest
import torch

from whisper_shrink import data, decode, eval as ev, load

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")


@pytest.fixture(scope="module")
def full():
    return load.load_full()


@pytest.fixture(scope="module")
def sw(full):
    return load.load_shrunk(*full)


def test_full_model_sane_on_practice(sw):
    items = data.practice_items()[:10]
    hyp = ev.transcribe(sw, [data.load_audio(x) for x in items])
    assert ev.set_cer([x["text"] for x in items], hyp) < 0.35


def test_loop_matches_hf_generate(full, sw):
    from transformers import GenerationConfig

    items = data.practice_items()[:3]
    audios = [data.load_audio(x) for x in items]
    ours = ev.transcribe(sw, audios)
    stock = load.stock_model(*full)
    stock.generation_config = GenerationConfig.from_pretrained(str(load.MODEL_DIR))
    ids = stock.generate(decode.features(audios), language="fa", task="transcribe", num_beams=1,
                         do_sample=False, max_new_tokens=decode.MAX_NEW)
    hf = [decode.ids_to_text([t for t in row.tolist()]) for row in ids]
    assert [ev.norm(x) for x in ours] == [ev.norm(x) for x in hf]


def test_runaway_stops_at_225(full):
    state, cfg = full
    keep = decode.prompt_ids() + decode.tokenizer().encode("ا", add_special_tokens=False)
    assert decode.EOT not in keep
    s2, c2 = load.apply_cuts(state, copy.deepcopy(cfg), {"vocab": keep})
    out = decode.greedy_ids(load.load_shrunk(s2, c2), decode.features([data.load_audio(data.practice_items()[0])]))
    assert len(out[0]) == decode.MAX_NEW


def test_score_set_resumes(sw, tmp_path, monkeypatch):
    items = data.practice_items()[:3]
    calls = []
    real = ev.transcribe

    def boom(s, audios, batch=8):
        calls.append(len(audios))
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(s, audios, batch)

    monkeypatch.setattr(ev, "transcribe", boom)
    with pytest.raises(KeyboardInterrupt):
        ev.score_set(sw, items, "t", cache_dir=tmp_path, chunk=2)
    calls.clear()
    monkeypatch.setattr(ev, "transcribe", lambda s, a, batch=8: (calls.append(len(a)), real(s, a, batch))[1])
    r = ev.score_set(sw, items, "t", cache_dir=tmp_path, chunk=2)
    assert calls == [1] and r["n"] == 3 and set(r["per_item"]) == {x["id"] for x in items}
