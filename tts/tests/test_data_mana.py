import shutil

import numpy as np
import pytest

from tts.data_mana import ensure_free, select_splits


_LET = "ابپتجچخدرزسشفکگلمنوه"


def _word(i):
    w = ""
    while True:
        w += _LET[i % 20]
        i //= 20
        if not i:
            return w


def _rows(n=1500, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rows.append({"id": f"r{i}", "text": "جمله " + _word(i) + " " + "ب" * (i % 9),
                     "dur": float(rng.uniform(2, 12)), "quality": "HIGH" if i % 4 else "MIDDLE"})
    return rows


def _len(text):
    return len(text)


def test_ensure_free_refuses():
    free = shutil.disk_usage("C:/").free / 1e9
    with pytest.raises(RuntimeError):
        ensure_free(free - 1)


def test_ensure_free_allows_small():
    ensure_free(0.01)


def test_selection_disjoint_and_sized():
    s = select_splits(_rows(), tok_len=_len)
    dur = {r["id"]: r["dur"] for r in _rows()}
    dev, test, pool = s["dev"], s["test"], s["pool"]
    assert len(dev) == 5 and len(test) == 100
    assert not (set(dev) & set(test)) and not (set(dev) & set(pool)) and not (set(test) & set(pool))
    assert 25 <= sum(dur[i] for i in dev) <= 40
    assert all(4 <= dur[i] <= 9 for i in dev)
    assert all(3 <= dur[i] <= 12 for i in test)
    assert sum(dur[i] for i in pool) >= 600


def test_selection_only_high_quality():
    rows = _rows()
    q = {r["id"]: r["quality"] for r in rows}
    s = select_splits(rows, tok_len=_len)
    assert all(q[i] == "HIGH" for k in ("dev", "test", "pool") for i in s[k])


def test_selection_excludes_digits_latin():
    rows = _rows()
    rows[1]["text"], rows[2]["text"], rows[3]["text"] = "سال 1403", "سال ۱۴۰۳", "hello سلام"
    s = select_splits(rows, tok_len=_len)
    chosen = {i for k in ("dev", "test", "pool") for i in s[k]}
    assert not {"r1", "r2", "r3"} & chosen


def test_selection_length_cap():
    rows = _rows()
    s = select_splits(rows, tok_len=lambda t: 401 if "ب" * 8 in t else 10)
    text = {r["id"]: r["text"] for r in rows}
    chosen = [i for k in ("dev", "test", "pool") for i in s[k]]
    assert all("ب" * 8 not in text[i] for i in chosen)


def test_selection_deterministic():
    assert select_splits(_rows(), tok_len=_len) == select_splits(_rows(), tok_len=_len)
