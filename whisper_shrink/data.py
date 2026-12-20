"""FLEURS splits: test (all fa_ir test), practice (100 fa_ir dev), contrast (30 dev clips per language)."""
from __future__ import annotations

import csv
import hashlib
import random
from functools import lru_cache
from typing import TypedDict

import numpy as np
import soundfile as sf

from whisper_shrink.fetch import ROOT, fetch_fleurs

SEED = 20261220
CONTRAST = ("en_us", "ar_eg", "tr_tr", "hi_in", "cmn_hans_cn")
N_PRACTICE, N_CONTRAST = 100, 30


class Item(TypedDict):
    id: str      # file name, unique per clip
    sent: str    # FLEURS sentence id (shared by recordings of the same sentence)
    path: str
    text: str    # raw_transcription
    lang: str


def _rows(lang: str, split: str) -> list[Item]:
    d = ROOT / "fleurs" / lang / split
    tsv = d / f"{split}.tsv"
    with open(tsv, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r]
    rows.sort(key=lambda r: r[1])
    return [Item(id=r[1], sent=r[0], path=str(d / r[1]), text=r[2], lang=lang) for r in rows]


@lru_cache(maxsize=None)
def _test() -> tuple:
    return tuple(_rows("fa_ir", "test"))


def test_items() -> list[Item]:
    return list(_test())


def practice_items() -> list[Item]:
    banned = {x["sent"] for x in _test()}
    pool = [r for r in _rows("fa_ir", "dev") if r["sent"] not in banned]
    return random.Random(SEED).sample(pool, N_PRACTICE)


def _contrast(lang: str) -> list[Item]:
    pool = _rows(lang, "dev")  # tsv fetched by fetch_contrast()
    return random.Random(SEED).sample(pool, N_CONTRAST)


def contrast_items() -> dict[str, list[Item]]:
    return {l: _contrast(l) for l in CONTRAST}


def fetch_contrast() -> None:
    for l in CONTRAST:
        from whisper_shrink.fetch import _download, FLEURS
        tsv = ROOT / "fleurs" / l / "dev" / "dev.tsv"
        if not tsv.exists():
            _download(FLEURS[0], f"data/{l}/dev.tsv", FLEURS[1], "dataset", tsv)
        fetch_fleurs(l, "dev", keep={x["id"] for x in _contrast(l)})


def load_audio(item: Item) -> np.ndarray:
    x, sr = sf.read(item["path"], dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == 16000, sr
    return x


def split_hash(items) -> str:
    return hashlib.sha256("\n".join(sorted(x["id"] for x in items)).encode()).hexdigest()[:16]
