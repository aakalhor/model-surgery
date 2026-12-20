"""Persian for Kokoro-82M v0.19 by a hand-designed weight edit.

Pure and deterministic: numpy + standard library, no audio, no data files.
Only token-table rows that English never uses are written (see ROWS); every other weight is untouched.

edit(state, vocab) -> (new_state, new_vocab, phoneme_map)
"""
import numpy as np

BERT = "bert.embeddings.word_embeddings.weight"
TENC = "text_encoder.embedding.weight"

# ---------------------------------------------------------------------------------------------
# 1. New sounds = hand-written blends of rows the English model already knows.
#    target symbol (an English-unused row) -> {source symbol: weight}
#    The same recipe is applied to both token tables.
# ---------------------------------------------------------------------------------------------
ROWS = {
    # kh (x): place of k, manner of h. With k <= 0.4 the stop closure is gone (measured), the noise keeps
    # the velar shape of the k release. Used twice in a row for length (see CFG["x"]).
    "x": {"k": 0.4, "h": 0.6},
    # q / gh, stop variant (word start, after a consonant, doubled): g pulled back with r-colouring;
    # still a voiced stop (closure dip about -32 dB)
    "ɢ": {"ɡ": 0.6, "ɹ": 0.4},
    # q / gh, fricative variant (after a vowel): voiced partner of x, no full closure
    "ʁ": {"ɡ": 0.4, "h": 0.3, "ɹ": 0.3},
    # rhotic continuant: half tap, half approximant. Used for r next to a consonant or a word edge,
    # and as the second half of the trill.
    "r": {"ɾ": 0.5, "ɹ": 0.5},
    # soft glottal stop: half English glottal stop (too t-like alone), half word gap
    "ʕ": {"ʔ": 0.5, " ": 0.5},
    # "!" and "?" rows are unused by English and carry no trained melody: make both a clean full stop.
    "!": {".": 1.0},
    "?": {".": 1.0},
}

# rows this edit is allowed to write (english_count == 0 in row_audit.json)
ENGLISH_UNUSED = ("x", "ɢ", "ʁ", "r", "ʕ", "!", "?")

CFG = {
    "stress": True,          # insert the primary-stress mark the model knows
    "tap": "ɾ",              # token for single r
    "vowels": {"æ": "æ", "e": "ɛ", "o": "ʊ", "ɒ": "ɑː", "i": "iː", "u": "uː"},
    "final_vowels": {"e": "e", "o": "o"},   # word-final: lax English vowels cannot end a word
    "initial_glottal": "",   # tokens for word-initial glottal stop
    "medial_glottal": "ʕ",   # glottal stop inside a word
    "trill": "ɾr",           # doubled r: tap + rhotic continuant = two tongue contacts, about twice as long
    "r_other": "r",          # r that is not between two vowels (word edge, next to a consonant)
    "x": "xx",               # two x tokens: about 120-150 ms of frication, like the dev recordings
    "l": "l",
    "qmark": "?",
    "question_final_stress": True,   # yes/no question: pitch peak on the last syllable
}

VOWELS = ("æ", "e", "o", "ɒ", "i", "u")
PUNCT = (".", ",", "?", "!")
# words that are never stressed (prepositions, conjunctions, object marker)
CLITIC_WORDS = {"væ", "ʔo", "dæɾ", "be", "ke", "ɾɒ", "ʔæz", "bɒ", "tɒ", "jɒ"}


def _stress_index(word):
    """index (into the phoneme list of one word) of the vowel that carries the stress, or None."""
    vi = [i for i, p in enumerate(word) if p in VOWELS]
    if not vi:
        return None
    s = "".join(word)
    if s in CLITIC_WORDS:
        return None
    if len(vi) == 1:
        return vi[0]
    # verbal prefixes mi- / nemi- attract the stress
    if s.startswith("mi") and len(vi) >= 3:
        return vi[0]
    if s.startswith("nemi") and len(vi) >= 3:
        return vi[0]
    # ezafe after a vowel: ...V + j e  -> stress stays on the syllable before
    if len(word) >= 3 and word[-1] == "e" and word[-2] == "j" and word[-3] in VOWELS:
        return vi[-2]
    # final -e after a consonant is most often the ezafe (or the unstressed-sounding final -e of the
    # front-end output); the front-end does not mark which, so keep the stress on the syllable before it
    if word[-1] == "e" and word[-2] not in VOWELS:
        return vi[-2]
    return vi[-1]


def _build_map(vocab, cfg):
    V = cfg["vowels"]

    def ids(s):
        return [vocab[c] for c in s]

    simple = {"p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ", "f": "f", "v": "v", "s": "s",
              "z": "z", "ʃ": "ʃ", "ʒ": "ʒ", "h": "h", "tʃ": "tʃ", "dʒ": "dʒ", "m": "m", "n": "n",
              "j": "j", "x": "x"}

    def phoneme_map(phonemes):
        out = []
        # split in words / separators
        words, cur = [], []
        for p in phonemes:
            if p == " " or p in PUNCT:
                if cur:
                    words.append(cur)
                    cur = []
                words.append(p)
            else:
                cur.append(p)
        if cur:
            words.append(cur)
        for wi, w in enumerate(words):
            if isinstance(w, str):
                if w == "?":
                    out += ids(cfg["qmark"])
                else:
                    out += ids(w)
                continue
            si = _stress_index(w) if cfg["stress"] else None
            if cfg["stress"] and cfg["question_final_stress"]:
                # last word before a "?": move the stress (= the pitch peak) to its last vowel
                rest = [x for x in words[wi + 1:] if x != " "]
                if rest and rest[0] == "?":
                    vi = [k for k, q in enumerate(w) if q in VOWELS]
                    if vi:
                        si = vi[-1]
            n = len(w)
            i = 0
            while i < n:
                p = w[i]
                prev = w[i - 1] if i > 0 else None
                nxt = w[i + 1] if i + 1 < n else None
                if p in VOWELS:
                    if si == i:
                        out += ids("ˈ")
                    if i == n - 1 and p in cfg["final_vowels"]:
                        out += ids(cfg["final_vowels"][p])
                    else:
                        out += ids(V[p])
                elif p == "ʔ":
                    out += ids(cfg["initial_glottal"] if i == 0 else cfg["medial_glottal"])
                elif p in ("ɾ", "r"):
                    if p == "r" or nxt in ("ɾ", "r"):
                        out += ids(cfg["trill"])
                        if nxt in ("ɾ", "r"):
                            i += 1
                    elif prev in VOWELS and nxt in VOWELS:
                        out += ids(cfg["tap"])
                    else:
                        out += ids(cfg["r_other"])
                elif p == "ɢ":
                    # stop at word start / after a consonant / when doubled; fricative after a vowel
                    if prev in VOWELS and nxt != "ɢ":
                        out += ids("ʁ")
                    else:
                        out += ids("ɢ")
                elif p == "l":
                    out += ids(cfg["l"])
                elif p == "x":
                    out += ids(cfg["x"])
                elif p in simple:
                    out += ids(simple[p])
                else:  # unknown symbol: fall back to a neutral vowel-less pause so ids stay valid
                    out += ids(" ")
                i += 1
        return [int(t) for t in out]

    return phoneme_map


def edit(state, vocab):
    new_state = dict(state)
    new_vocab = dict(vocab)
    B = np.array(state[BERT], copy=True)
    T = np.array(state[TENC], copy=True)
    for sym, recipe in ROWS.items():
        if sym not in ENGLISH_UNUSED:
            raise ValueError("refusing to write a row English uses: %r" % sym)
        tid = vocab[sym]
        B[tid] = sum(np.float32(w) * state[BERT][vocab[s]] for s, w in recipe.items())
        T[tid] = sum(np.float32(w) * state[TENC][vocab[s]] for s, w in recipe.items())
    new_state[BERT] = B.astype(state[BERT].dtype)
    new_state[TENC] = T.astype(state[TENC].dtype)
    return new_state, new_vocab, _build_map(new_vocab, CFG)
