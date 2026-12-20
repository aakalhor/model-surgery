"""Persian for Kokoro-82M v0.19 by a hand-designed token-table edit (no training, no fitting).

edit(state, vocab) -> (new_state, new_vocab, phoneme_map)

Only rows of the two token tables that English never uses are written (see CFG["rows"] below); every other
weight is returned untouched. All numbers are written here by hand; nothing is loaded from disk.
See NOTES.md for the reasoning behind each recipe.
"""
import numpy as np

BK = "bert.embeddings.word_embeddings.weight"   # 178 x 128: drives duration, pitch and loudness
TK = "text_encoder.embedding.weight"            # 178 x 512: drives the spectral content

# ---------------------------------------------------------------------------------------------------
# New rows. Each is a hand-written linear recipe over rows English already uses.
#   "B": recipe for the PL-BERT row (prosody: how long / how loud / voiced or not)
#   "T": recipe for the text-encoder row (what it sounds like)
# The symbols on the left are existing vocab entries with english_count == 0.
# ---------------------------------------------------------------------------------------------------
CFG = {
    "rows": {
        # خ  /x/: place of k, manner of h (voiceless fricative).
        "x": {"B": {"ʃ": 1.0}, "T": {"h": 2.0, "ɔ": 1.0, "k": 1.0, "t": -1.0}},
        # ق/غ word-initial or after a consonant: a voiced stop behind g.
        "ɢ": {"B": {"ɡ": 1.0}, "T": {"ɡ": 1.5, "d": -0.5}},
        # ق/غ between vowels: voiced back fricative (the voiced partner of x).
        "ʁ": {"B": {"ɡ": 1.0}, "T": {"ɡ": 1.0, "v": 0.5, "b": -0.5, "ð": 0.5, "d": -0.5}},
        # opening between the taps of a trill: sounds like a neutral vowel, timed like a tap.
        "r": {"B": {"ɾ": 1.0}, "T": {"ə": 1.0}},
        # ر outside the flap position: English ɹ with its lip rounding (w-ness) taken out.
        "ɽ": {"B": {"ɹ": 1.0}, "T": {"ɹ": 1.5, "w": -0.5}},
        # light l for the coda: l with the "w-ness" (velarisation) taken out.
        "ɭ": {"B": {"l": 1.0}, "T": {"l": 1.5, "w": -0.5, "ɛ": 0.7, "ʊ": -0.7}},
        # ! and ? were never seen in English training: give them the sentence-final row.
        "!": {"B": {".": 1.0}, "T": {".": 1.0}},
        "?": {"B": {".": 1.0}, "T": {".": 1.0}},
    },
    # Persian vowel -> token string
    "vowels": {"æ": "æ", "e": "ɛ", "o": "ʊ", "ɒ": "ɑː", "i": "i", "u": "uː"},
    "vowels_stressed": {},        # optional different token string under the word stress
    "ej": "eɪ",                   # token(s) for e+j before a consonant / word end ("" = ɛ j)
    "h_coda": ["h", "h"],         # h before a consonant (a single English h is dropped there)
    "l_coda": ["ɭ"],              # l not followed by a vowel (English makes it dark)
    "ae_nasal": "ɐ",              # token(s) for æ before n/m ("" = same as elsewhere)
    "x": ["x"],
    "q_lenis": "vv",              # "vv": lenis only between vowels; "postv": also in the coda
    "q_initial": ["ɢ"],
    "q_medial": ["ʁ"],
    # "natural": Tehran-style: V?C and final V? lengthen the vowel, V?V is a hiatus, C?V nothing.
    # "drop": nothing at all. "token": the tokens in glottal_medial.
    "glottal_mode": "natural",
    "glottal_medial": ["ʔ"],
    "glottal_initial": [],        # word-initial: English vowel onsets already have it
    "tap": ["ɾ"],                 # between vowels, next vowel unstressed (where English has its flap)
    "tap_prestress": ["ɽ"],       # between vowels, next vowel stressed
    "stop_fix": True,             # write intervocalic t/d twice (see phoneme_map)
    "t_fix": "none",              # "secondary": secondary stress after intervocalic t/d (stops flapping)
    "tap_initial": ["ɽ"],         # word-initial
    "tap_coda": ["ɽ"],            # before a consonant or word-final
    "tap_postc": ["ɽ"],           # after a consonant, before a vowel
    "trill": ["ɾ", "r", "ɾ"],
    "geminate": "double",         # "double": C C ; "single": C
    "stress": "lexical",          # "lexical" | "none" | "all"
    "secondary": False,           # add secondary stress to the other full vowels of content words
    "question": ["?"],
    "exclaim": ["!"],
}

VOWELS = set("æeoɒiu")
PUNCT = set(".,?!")
PLAIN = {"p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "ɡ", "f": "f", "v": "v", "s": "s",
         "z": "z", "ʃ": "ʃ", "ʒ": "ʒ", "h": "h", "m": "m", "n": "n", "l": "l", "j": "j",
         "tʃ": "tʃ", "dʒ": "dʒ"}
# one-syllable function words and clitics that stay unstressed
UNSTRESSED = {"væ", "dæɾ", "be", "ke", "ʔæz", "ʔo", "o", "e", "je", "ʔe", "ʔi", "i"}


# words that would get secondary stress. Left empty on purpose: measured, a secondary stress mark
# makes a short word shorter (ɹˌɑː 100 ms, ɹɑː 125 ms, ɹˈɑː 125-150 ms), so ɾɒ, bɒ, ʔin ... simply
# take the normal one-syllable rule (primary stress).
WEAK = set()
# question words: a question that has one falls at the end like a statement
WH = {"tʃe", "tʃi", "ki", "kodʒɒ", "tʃeɾɒ", "tʃænd", "tʃetoɾ", "kodɒm", "kej", "tʃegune", "tʃeɢædɾ"}


def _recipe(table, vocab, rec):
    out = np.zeros(table.shape[1], dtype=np.float64)
    for sym, w in rec.items():
        out += w * table[vocab[sym]].astype(np.float64)
    return out.astype(table.dtype)


def _stress_index(word, mode):
    """index (into the phoneme list `word`) of the vowel that carries the word stress, or None."""
    vi = [i for i, p in enumerate(word) if p in VOWELS]
    if not vi or mode == "none":
        return None
    key = "".join(word)
    if key in UNSTRESSED:
        return None
    if key in WEAK:
        return -1
    n = len(vi)
    if n == 1:
        return vi[0]
    # verb prefixes carry the stress: mi-..., nemi-...
    if n >= 3 and key.startswith("mi"):
        return vi[0]
    if n >= 3 and key.startswith("nemi"):
        return vi[0]
    # object marker written together: ...ɾɒ stays unstressed only as its own word (handled above)
    last = word[vi[-1]]
    ends_in_vowel = vi[-1] == len(word) - 1
    # final -e is nearly always the ezafe (or -je after a vowel): stress stays on the syllable before
    if ends_in_vowel and last == "e":
        return vi[-2]
    return vi[-1]


def make_map(cfg, vocab):
    V = cfg["vowels"]

    def ids(s):
        return [vocab[c] for c in s]

    def phoneme_map(phonemes):
        phonemes = [p for p in phonemes if p != ""]
        # split into words / punctuation
        items, cur = [], []
        for p in phonemes:
            if p == " " or p in PUNCT:
                if cur:
                    items.append(("w", cur))
                    cur = []
                items.append(("p", p))
            else:
                cur.append(p)
        if cur:
            items.append(("w", cur))
        # yes/no question (ends in ?, has no question word): the last word before each ? takes
        # its pitch accent on its final syllable, the nearest thing this model has to a rise
        rise = set()
        words_so_far, has_wh = [], False
        for n_it, (kind, it) in enumerate(items):
            if kind == "w":
                words_so_far.append(n_it)
                has_wh = has_wh or "".join(it) in WH
            elif it in ".?!":
                if it == "?" and words_so_far and not has_wh:
                    rise.add(words_so_far[-1])
                words_so_far, has_wh = [], False
        out = []
        for n_it, (kind, it) in enumerate(items):
            if kind == "p":
                if it == "?":
                    out += [vocab[c] for c in cfg["question"]]
                elif it == "!":
                    out += [vocab[c] for c in cfg["exclaim"]]
                else:
                    out.append(vocab[it])
                continue
            w = it
            si = _stress_index(w, cfg["stress"])
            if n_it in rise and cfg["stress"] != "none":
                vi = [k for k, q in enumerate(w) if q in VOWELS]
                if vi:
                    si = vi[-1]
            weak = si == -1
            if weak:
                si = None
            content = si is not None
            i = 0
            while i < len(w):
                p = w[i]
                prev = w[i - 1] if i > 0 else None
                nxt = w[i + 1] if i + 1 < len(w) else None
                if p in VOWELS:
                    if cfg["stress"] == "all" or i == si:
                        out.append(vocab["ˈ"])
                    elif (cfg["secondary"] and content) or weak:
                        out.append(vocab["ˌ"])
                    elif cfg["t_fix"] == "secondary" and prev in ("t", "d") and i >= 2 and w[i - 2] in VOWELS:
                        # English flaps t/d before an unstressed vowel; Persian never does
                        out.append(vocab["ˌ"])
                    nn = w[i + 2] if i + 2 < len(w) else None
                    if p == "æ" and nxt in ("n", "m") and cfg["ae_nasal"]:
                        out += ids(cfg["ae_nasal"])   # English raises æ before a nasal
                    elif p == "e" and nxt == "j" and nn not in VOWELS and cfg["ej"]:
                        out += ids(cfg["ej"])         # the diphthong ej = English "ay"
                        i += 1
                    elif i == si and p in cfg["vowels_stressed"]:
                        out += ids(cfg["vowels_stressed"][p])
                    else:
                        out += ids(V[p])
                elif p in ("ɾ", "r"):
                    if p == "r" or nxt in ("ɾ", "r"):
                        out += [vocab[c] for c in cfg["trill"]]
                        if nxt in ("ɾ", "r"):
                            i += 1
                    elif prev is None:
                        out += [vocab[c] for c in cfg["tap_initial"]]
                    elif nxt is None or nxt not in VOWELS:
                        out += [vocab[c] for c in cfg["tap_coda"]]
                    elif prev not in VOWELS:
                        out += [vocab[c] for c in cfg["tap_postc"]]
                    elif cfg["stress"] == "all" or i + 1 == si or (cfg["secondary"] and content):
                        out += [vocab[c] for c in cfg["tap_prestress"]]
                    else:
                        out += [vocab[c] for c in cfg["tap"]]
                elif p == "ʔ":
                    if i == 0:
                        out += [vocab[c] for c in cfg["glottal_initial"]]
                    elif cfg["glottal_mode"] == "token":
                        out += [vocab[c] for c in cfg["glottal_medial"]]
                    elif cfg["glottal_mode"] == "natural":
                        if prev in VOWELS and (nxt is None or nxt not in VOWELS):
                            if out and out[-1] != vocab["ː"]:
                                out.append(vocab["ː"])
                elif p == "x":
                    out += [vocab[c] for c in cfg["x"]]
                    if nxt == "x" and cfg["geminate"] == "single":
                        i += 1
                elif p == "ɢ":
                    # lenis position: after a vowel and not starting a stressed syllable
                    medial = prev in VOWELS and (nxt is None or nxt not in VOWELS or
                                                 not (i + 1 == si or cfg["stress"] == "all"))
                    if cfg["q_lenis"] == "vv":
                        medial = prev in VOWELS and nxt in VOWELS and i + 1 != si
                    out += [vocab[c] for c in (cfg["q_medial"] if medial else cfg["q_initial"])]
                elif (p == "h" and prev in VOWELS and nxt is not None and nxt not in VOWELS
                      and nxt not in ("h", "s", "z", "ʃ", "ʒ", "f", "x")):
                    out += [vocab[c] for c in cfg["h_coda"]]
                elif p == "l" and (nxt is None or nxt not in VOWELS) and nxt != "l":
                    out += [vocab[c] for c in cfg["l_coda"]]
                elif p in ("tʃ", "dʒ") and nxt == p:
                    # long affricate = long closure, one release (t tʃ), not two affricates
                    out += ids(PLAIN[p][0])
                elif p in PLAIN:
                    out += ids(PLAIN[p])
                    if nxt == p and cfg["geminate"] == "single":
                        i += 1
                    elif (cfg["stop_fix"] and p in ("t", "d") and prev in VOWELS and nxt in VOWELS):
                        # the English model flaps a single t/d between vowels (measured: 0-25 ms
                        # closure); written twice it makes a full stop like single p/k (75 ms)
                        out += ids(PLAIN[p])
                else:
                    # unknown symbol: use it if the vocab has it, else skip (never return a bad id)
                    for c in p:
                        if c in vocab:
                            out.append(vocab[c])
                i += 1
        if not out:
            out = [vocab[" "]]
        return [int(t) for t in out]

    return phoneme_map


def build(state, vocab, cfg):
    new_state = dict(state)
    new_vocab = dict(vocab)
    B = np.array(state[BK], copy=True)
    T = np.array(state[TK], copy=True)
    for sym, rec in cfg["rows"].items():
        if sym not in new_vocab:
            new_vocab[sym] = max(new_vocab.values()) + 1
            B = np.concatenate([B, np.zeros((1, B.shape[1]), B.dtype)])
            T = np.concatenate([T, np.zeros((1, T.shape[1]), T.dtype)])
        i = new_vocab[sym]
        B[i] = _recipe(state[BK], vocab, rec["B"])
        T[i] = _recipe(state[TK], vocab, rec["T"])
    new_state[BK] = B
    new_state[TK] = T
    return new_state, new_vocab, make_map(cfg, new_vocab)


def edit(state, vocab):
    return build(state, vocab, CFG)
