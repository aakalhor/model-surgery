"""Baseline 1: each Persian phoneme -> itself if English uses it, else its nearest English sound."""
from tts.baselines.common import make_map
from tts.inventory import PERSIAN_PHONEMES
from tts.kokoro_io import Base
from tts.system import System

# Only consulted for symbols English never uses. ɡ is U+0261 (v0.19's English g; ASCII g is untrained).
NAIVE_FALLBACK = {"x": "k", "ɢ": "ɡ", "g": "ɡ", "ʔ": "", "r": "ɹ", "ɾ": "ɹ", "ɒ": "ɑ", "e": "ɛ", "o": "ɔ"}


def naive_system(base: Base) -> System:
    return System("naive", base, make_map(base, NAIVE_FALLBACK))


def as_is_system(base: Base) -> System:
    """No edit at all: every Persian phoneme goes to the model's own row for that symbol (x, r, ɢ, e, o...),
    trained or not; only ASCII g (an untrained duplicate) goes to the IPA ɡ row."""
    own = {s: base.vocab[s] for s in PERSIAN_PHONEMES if s in base.vocab and s != "g"}
    return System("as_is", base, make_map(base, {"g": "ɡ"}, own))
