import numpy as np
import pytest

from tts.baselines.grad_rows import ctc_items, english_items, fit_rows
from tts.kokoro_io import load_base


@pytest.fixture(scope="module")
def base():
    return load_base()


def test_only_new_rows_change(base):
    items = ctc_items(base, "ctc")[:2]
    rows = [base.vocab["x"], base.vocab["ɢ"]]
    state, hist = fit_rows(base, items, rows, "ctc", steps=5, lr=1e-2, seed=0)
    before = base.model_state()
    for k in before:
        if k in base.table_names:
            mask = np.ones(len(before[k]), bool)
            mask[rows] = False
            assert np.array_equal(before[k][mask], state[k][mask]), k
        else:
            assert np.array_equal(before[k], state[k]), k


def test_keep_best_returns_lowest_loss_rows(base):
    """Shipped config (lr 1e-3): the returned rows are those at the lowest dev loss, i.e. identical to a
    deterministic run stopped at that step."""
    items = ctc_items(base, "ctc")[:2]
    rows = [base.vocab["x"]]
    best, hist = fit_rows(base, items, rows, "ctc", steps=4, lr=1e-3, seed=0, keep_best=True)
    k = int(np.argmin(hist))
    ref, _ = fit_rows(base, items, rows, "ctc", steps=k, lr=1e-3, seed=0)
    for name in base.table_names:
        assert np.array_equal(best[name], ref[name]), name


def test_english_sanity(base):
    """Zero three English rows, then fit them back on 5 English sentences: English CTC loss must drop."""
    rows = [base.vocab[s] for s in ("k", "s", "t")]
    state = base.model_state()
    for name in base.table_names:
        state[name][rows] = 0
    from tts.kokoro_io import build_from_state
    broken = build_from_state(base, state, base.vocab)
    items = english_items(broken)
    _, hist = fit_rows(broken, items, rows, "en", steps=50, lr=1e-2, seed=0)
    print("english loss step0", hist[0], "step50", hist[-1])
    assert hist[-1] < hist[0]


def test_resume_matches_single_run(base, tmp_path):
    items = ctc_items(base, "ctc")[:1]
    rows = [base.vocab["x"]]
    one, h1 = fit_rows(base, items, rows, "ctc", steps=4, lr=1e-3, seed=0)
    ck = tmp_path / "ck.pt"
    _, ha = fit_rows(base, items, rows, "ctc", steps=4, lr=1e-3, seed=0, ckpt=ck, chunk=2)
    assert len(ha) == 2  # losses before step 1 and step 2
    two, hb = fit_rows(base, items, rows, "ctc", steps=4, lr=1e-3, seed=0, ckpt=ck, chunk=2)
    assert len(hb) == 5
    for k in base.table_names:
        assert np.array_equal(one[k], two[k]), k


def test_training_is_deterministic(base):
    items = ctc_items(base, "ctc")[:1]
    rows = [base.vocab["x"]]
    a, ha = fit_rows(base, items, rows, "ctc", steps=3, lr=1e-3, seed=0)
    b, hb = fit_rows(base, items, rows, "ctc", steps=3, lr=1e-3, seed=0)
    assert ha == hb
    for k in base.table_names:
        assert np.array_equal(a[k], b[k]), k
