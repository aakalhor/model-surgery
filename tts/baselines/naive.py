"""Baseline 1: each Persian phoneme -> itself if English uses it, else its nearest English sound."""
from tts.baselines.common import make_map
from tts.inventory import PERSIAN_PHONEMES
from tts.kokoro_io import Base
from tts.system import System

# Only consulted for symbols English never uses. ɡ is U+0261 (v0.19's English g; ASCII g is untrained).
NAIVE_FALLBACK = {"x": "k", "ɢ": "ɡ", "g": "ɡ", "ʔ": "", "r": "ɹ", "ɾ": "ɹ", "ɒ": "ɑ", "e": "ɛ", "o": "ɔ"}


def naive_map(base: Base, own_rows: dict[str, int] | None = None):
    """The naive map; baselines 2 and 3 reuse it with their own rows for the sounds they build."""
    m = make_map(base, NAIVE_FALLBACK, own_rows)
    # spec §7.3: the naive map drops ʔ; ʔ is English-used, so the fallback above never reaches it
    return lambda ipa: m([p for p in ipa if p != "ʔ"])


def naive_system(base: Base) -> System:
    return System("naive", base, naive_map(base))


VOWELS = ("æ", "e", "o", "ɒ", "i", "u")
BOUNDARY = (" ", ".", ",", "?", "!")


def rule_map_system(base: Base) -> System:
    """No-LLM rule baseline from the sound guide alone: every Persian phoneme with a NAIVE_FALLBACK entry
    takes it even if English uses the symbol (ʔ dropped, e→ɛ, o→ɔ, ɒ→ɑ, ɾ/r→ɹ, x→k, ɢ→ɡ), and a primary
    stress mark goes before the last vowel of every word (the guide: Persian stresses the final syllable).
    Written after the Stage 1 results were seen (review I3)."""
    def one(p):
        if p in NAIVE_FALLBACK:
            f = NAIVE_FALLBACK[p]
            return [base.vocab[f]] if f else []
        return [base.vocab[c] for c in p]

    def pmap(ipa):
        out, word = [], []

        def flush():
            last = max((i for i, p in enumerate(word) if p in VOWELS), default=None)
            for i, p in enumerate(word):
                if i == last:
                    out.append(base.vocab["ˈ"])
                out.extend(one(p))
            word.clear()

        for p in ipa:
            if p in BOUNDARY:
                flush()
                out.append(base.vocab[p])
            else:
                word.append(p)
        flush()
        return out

    return System("rule_map", base, pmap)


def as_is_system(base: Base) -> System:
    """No edit at all: every Persian phoneme goes to the model's own row for that symbol (x, r, ɢ, e, o...),
    trained or not; only ASCII g (an untrained duplicate) goes to the IPA ɡ row."""
    own = {s: base.vocab[s] for s in PERSIAN_PHONEMES if s in base.vocab and s != "g"}
    return System("as_is", base, make_map(base, {"g": "ɡ"}, own))
