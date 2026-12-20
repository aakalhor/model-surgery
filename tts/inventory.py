"""Persian phoneme inventory (from the frozen guide) and fixed English sentence sets."""
from pathlib import Path

PERSIAN_PHONEMES = tuple("p b t d k g ʔ ɢ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ r j æ e o ɒ i u".split())
_MULTI = ("tʃ", "dʒ")
HARVARD = Path(__file__).resolve().parent / "data" / "harvard.txt"


def split_ipa(s: str) -> list[str]:
    """Split an IPA string into phonemes: tʃ and dʒ stay whole, every other char is one item."""
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if two in _MULTI:
            out.append(two)
            i += 2
        else:
            out.append(s[i])
            i += 1
    return out


def harvard() -> list[str]:
    return HARVARD.read_text(encoding="utf-8").splitlines()


def retention_sentences() -> list[str]:
    """Harvard lists 1-5: the English-retention test set."""
    return harvard()[:50]


def editor_english_sentences() -> list[str]:
    """Harvard lists 6-10: English examples the editor may see."""
    return harvard()[50:100]


# English sentences with the punctuation the Harvard lists lack; synthesized audio must stay identical
PUNCT_SENTENCES = (
    "Is it raining outside today?",
    "Stop right there!",
    "Wait; the train is late: take the bus.",
    "\"Really?\" she asked \u2014 and then she laughed!",
)
