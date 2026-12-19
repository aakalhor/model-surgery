import pytest

from tts.kokoro_io import load_base
from tts.row_audit import row_audit


@pytest.fixture(scope="module")
def rows():
    return row_audit(load_base())


def test_untrained_definition(rows):
    for r in rows:
        assert r["untrained"] == (r["english_count"] == 0)


def test_english_r_is_used(rows):
    by = {r["symbol"]: r for r in rows}
    assert by["ɹ"]["english_count"] > 0
    assert by["ɹ"]["untrained"] is False


def test_row_fields(rows):
    need = {"symbol", "index", "english_count", "norm_plbert", "norm_textenc",
            "nearest_used_symbol", "cos_nearest", "untrained"}
    assert all(need <= set(r) for r in rows)


def test_british_symbols_counted(rows):
    by = {r["symbol"]: r for r in rows}
    assert by["ɒ"]["english_count"] > 0  # en-gb "lot"
