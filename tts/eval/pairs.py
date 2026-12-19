"""The 30 frozen test minimal pairs (tts/minimal_pairs_test.md) and the carrier sentence."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from tts.inventory import split_ipa

PAIRS_MD = Path(__file__).resolve().parents[1] / "minimal_pairs_test.md"
CARRIER_TEXT = "کلمهٔ {} را بگو"
# Same conventions as the frozen G2P: ezafe written as -je, را with a tap, no stress marks
CARRIER_IPA = "kælæmeje {} ɾɒ begu."


@dataclass(frozen=True)
class Pair:
    idx: int
    contrast: str
    a_word: str
    a_ipa: str
    b_word: str
    b_ipa: str


def load_pairs() -> list[Pair]:
    out = []
    for line in PAIRS_MD.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 8 and cells[0].isdigit():
            out.append(Pair(int(cells[0]), re.sub(r"\s+", "", cells[1].replace("(control)", "")),
                            cells[2], cells[3], cells[5], cells[6]))
    return out


def carrier_ipa(word_ipa: str) -> list[str]:
    return split_ipa(CARRIER_IPA.format(word_ipa))


def pair_correct(asr, audio, sr: int, true_word: str, other_word: str) -> bool:
    """Forced choice: correct iff the recognizer gives the carrier with the true word a strictly higher
    log-likelihood than the carrier with the other word. Ties are wrong."""
    ll_true, ll_other = asr.score(audio, sr, [CARRIER_TEXT.format(true_word), CARRIER_TEXT.format(other_word)])
    return ll_true > ll_other


def scorable_pairs() -> list[Pair]:
    """Pairs a text recognizer can score: drops pairs whose carrier texts are identical once diacritics are
    removed (pair 20, کُرّه/کَره: Persian spelling does not mark the trill). Those are judged by ear."""
    from tts.eval.asr import _norm_fa

    return [p for p in load_pairs()
            if _norm_fa(CARRIER_TEXT.format(p.a_word)) != _norm_fa(CARRIER_TEXT.format(p.b_word))]


def pair_stats(correct: int, n: int) -> dict:
    """Accuracy over n forced-choice trials, one-sided exact binomial p against chance (0.5), Wilson 95% CI."""
    from math import comb, sqrt

    p = sum(comb(n, k) for k in range(correct, n + 1)) / 2 ** n
    acc = correct / n
    z = 1.959964
    c = (acc + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"correct": correct, "n": n, "acc": acc, "p_one_sided": p, "ci95": [c - h, c + h]}
