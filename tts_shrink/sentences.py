"""Sentence sets: Farsi test/practice (FLEURS fa_ir), contrast texts, English-in-Farsi (hand-checked)."""
from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from whisper_shrink import data

N_TEST, N_PRACTICE, N_CONTRAST = 150, 40, 30
SEED_TEST, SEED_CS = 20261222, 20261223
CONTRAST = ("en_us", "tr_tr", "hi_in")
CS_FILE = Path(__file__).parent / "data" / "code_switch.json"
BAKEOFF = Path(__file__).parent / "bakeoff" / "sentences.json"


class EnWord(TypedDict):
    word: str
    fa: list[str]


class Sent(TypedDict):
    id: str
    text: str
    en: list[EnWord]


class NotChecked(RuntimeError):
    """code_switch.json has not been checked by Amirali yet."""


def _unique(lang: str, split: str, lo: int = 6, hi: int = 25) -> list[Sent]:
    seen, out = set(), []
    for r in data._rows(lang, split):
        if r["sent"] in seen:
            continue
        seen.add(r["sent"])
        if lo <= len(r["text"].split()) <= hi:
            out.append(Sent(id=f"{lang}_{split}_{r['sent']}", text=r["text"], en=[]))
    return out


def _bakeoff_rows() -> list[dict]:
    return json.loads(BAKEOFF.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _test() -> tuple:
    return tuple(random.Random(SEED_TEST).sample(_unique("fa_ir", "test"), N_TEST))


def test_fa() -> list[Sent]:
    return list(_test())


def practice_fa() -> list[Sent]:
    """40 FLEURS fa_ir *train* sentences (text only): only 21 dev sentences survive the
    bake-off and Whisper-practice exclusions. Any sentence whose text is in the test set,
    the bake-off or the Whisper practice set is excluded."""
    banned_sent = {x["sent"] for x in _bakeoff_rows()} | {x["sent"] for x in data.practice_items()}
    banned_text = {s["text"] for s in _test()} | {x["text"] for x in _bakeoff_rows()}
    pool = [s for s in _unique("fa_ir", "train")
            if s["id"].rsplit("_", 1)[1] not in banned_sent and s["text"] not in banned_text]
    return random.Random(SEED_TEST).sample(pool, N_PRACTICE)


def contrast() -> dict[str, list[Sent]]:
    return {l: random.Random(SEED_TEST).sample(_unique(l, "dev"), N_CONTRAST) for l in CONTRAST}


def _cs() -> tuple[list[Sent], list[Sent]]:
    raw = json.loads(CS_FILE.read_text(encoding="utf-8"))
    if raw.get("checked_by") != "Amirali":
        raise NotChecked(f"{CS_FILE.name} needs Amirali's check first")
    sents = [Sent(id=f"cs_{i:02d}", text=s["text"], en=s["en"]) for i, s in enumerate(raw["sentences"])]
    order = list(range(len(sents)))
    random.Random(SEED_CS).shuffle(order)
    return [sents[i] for i in order[:50]], [sents[i] for i in order[50:]]


def cs_test() -> list[Sent]:
    return _cs()[0]


def cs_practice() -> list[Sent]:
    return _cs()[1]


def set_hash(sents) -> str:
    return hashlib.sha256("\n".join(sorted(s["id"] for s in sents)).encode()).hexdigest()[:16]
