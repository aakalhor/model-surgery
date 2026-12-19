"""Shared helpers for phoneme maps: which v0.19 rows English uses, and the basic symbol rules."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from tts.kokoro_io import Base, UnknownSymbolError

AUDIT = Path(__file__).resolve().parents[1] / "artifacts" / "row_audit.json"
PASS_THROUGH = (" ", ".", ",", "?", "!")


@lru_cache(maxsize=1)
def used_symbols() -> frozenset[str]:
    return frozenset(r["symbol"] for r in json.loads(AUDIT.read_text(encoding="utf-8")) if r["english_count"] > 0)


def make_map(base: Base, fallback: dict[str, str], own_rows: dict[str, int] | None = None):
    """Phoneme map: pass-through tokens and English-used symbols map to themselves; multi-char symbols
    (tʃ, dʒ) to their chars; `own_rows` symbols to their own row; others via `fallback` ("" drops)."""
    own_rows = own_rows or {}
    used = used_symbols()

    def one(sym: str) -> list[int]:
        if sym in own_rows:
            return [own_rows[sym]]
        if sym in PASS_THROUGH or sym in used:
            return [base.vocab[sym]]
        if len(sym) > 1 and all(c in used for c in sym):
            return [base.vocab[c] for c in sym]
        if sym in fallback:
            return [base.vocab[fallback[sym]]] if fallback[sym] else []
        raise UnknownSymbolError(sym)

    def pmap(ipa: list[str]) -> list[int]:
        return [t for s in ipa for t in one(s)]

    return pmap
