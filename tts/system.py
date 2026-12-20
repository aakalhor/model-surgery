"""A System = edited Kokoro weights + a phoneme map from Persian IPA (G2P output) to token ids."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from tts.kokoro_io import Base, build_from_state, tokens_from_ipa

PhonemeMap = Callable[[list[str]], list[int]]


@dataclass
class System:
    name: str
    base: Base
    phoneme_map: PhonemeMap


def system_from_edit(base: Base, edit_fn, name: str = "edit") -> System:
    """edit_fn(state: dict[str, np.ndarray], vocab: dict[str,int]) -> (state, vocab, phoneme_map).
    It gets fresh copies; the base is never mutated."""
    state, vocab, pmap = edit_fn(base.model_state(), dict(base.vocab))
    return System(name, build_from_state(base, state, vocab), pmap)


def identity_system(base: Base, name: str = "identity") -> System:
    return System(name, base, lambda ipa: tokens_from_ipa(base, ipa))
