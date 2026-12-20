"""Persian edit for Kokoro-82M v0.19.  See NOTES.md for the reasoning behind every rule.

Pure and deterministic: numpy + standard library only, loads no audio and no data files.

What it changes in the weights
------------------------------
Only rows of the two token tables that English never uses (capital-letter rows, english_count = 0,
never trained: PL-BERT norm ~0.2).  Each new row is written by hand as a weighted sum of existing
rows, with *different* recipes for the two tables, because the two tables do different jobs:

  text_encoder row  -> the spectral colour of the sound (place, voicing, noise type)
  PL-BERT row       -> its prosody: duration, energy contour, whether a closure/silence is made

Everything else (all other rows, all other weights) is returned untouched.
"""
import numpy as np

# private symbol -> (text-encoder recipe, PL-BERT recipe); recipes are {existing symbol: weight}
ROWS = {
    # خ /x/: place between k and h, manner of a fricative.  Spectral colour = 0.6 h + 0.4 k;
    # prosody of a sibilant (ʃ) so that the energy stays up and no stop closure is produced.
    "Y": ({"h": 0.6, "k": 0.4}, {"ʃ": 1.0}),
    # ق/غ /ɢ/: voiced, further back than g: half-way between English ɡ and the uvular ʁ row;
    # prosody of ɡ (a voiced stop with a closure).
    "G": ({"ɡ": 0.5, "ʁ": 0.5}, {"ɡ": 1.0}),
    # ع/ء /ʔ/: a short silence with sharp edges.  Colour = the model's own silence (the space row);
    # prosody of t, which gives a 2-3 frame stop-like gap and no phrase break.
    "Q": ({" ": 1.0}, {"t": 1.0}),
    # Persian /o/: pure mid back rounded vowel, between English o (of "oʊ") and ʊ.
    "O": ({"o": 0.5, "ʊ": 0.5}, {"o": 0.5, "ʊ": 0.5}),
    # h after a vowel (ده، صبح، شهر): colour of h, prosody of f (a fricative English allows in codas).
    "H": ({"h": 1.0}, {"f": 1.0}),
    # trilled ر: R = one contact of the trill: colour of the tap row r, prosody of the English flap ɾ
    # (a stable ~2-frame contact).  Trill = R ə R: two contacts with a very short opening between.
    "R": ({"r": 1.0}, {"ɾ": 1.0}),
}

CFG = {
    "x": "Y", "x_coda": "Y", "gh_v": "G", "gh_c": "G", "r": "r", "r_coda": "r", "trill": "RəR",
    "glottal": "Q", "o": "O", "e": "ɛ", "a": "æ", "aa": "ɑː", "i": "iː", "u": "uː",
    "stress": True, "final_dot": True, "lead": "", "h_coda": "H", "stress_short": "ˌ",
    "d_iv": "dd", "t_iv": "tt", "e_final": "penult", "sec_all": "all", "e_pause": "ˈɪː",
    "first_primary": True,
}
VOW = set("æeoɒiu")
LONG = set("ɒiu")
# clitic-like function words: never get the primary stress
FUNC = {"væ", "dæɾ", "be", "ke", "ɾɒ", "ʔæz", "bɒ", "tɒ", "ʔo", "o", "je", "e"}


def _stress_index(word, cfg=None):
    """Index (into the phoneme list) of the vowel that carries the word stress, or None."""
    vi = [k for k, p in enumerate(word) if p in VOW]
    if not vi:
        return None
    s = "".join(word)
    if s in FUNC:
        return None
    if len(vi) == 1:
        return vi[0]
    # verb prefixes mi- / nemi- take the stress
    if len(vi) >= 3 and (s.startswith("mi") or s.startswith("nemi") or s.startswith("næmi")):
        return vi[0]
    # ezafe after a vowel (-je): stress stays on the syllable before it
    if s.endswith("je") and len(word) >= 3 and word[-3] in VOW:
        return vi[-2]
    # indefinite -i after a vowel (xɒne-i): unstressed
    if word[-1] == "i" and word[-2] in VOW:
        return vi[-2]
    # personal verb endings -æd / -ænd are unstressed
    if s.endswith("ænd") or s.endswith("æd"):
        return vi[-2]
    # final -e inside a phrase is most often the ezafe: keep the stress before it
    if word[-1] == "e":
        return vi[-1] if (cfg or CFG)["e_final"] == "final" else vi[-2]
    # default: last syllable
    return vi[-1]


def _word_tokens(word, cfg, prepausal=False):
    out = []
    st = _stress_index(word, cfg) if cfg["stress"] else None
    # a word-final -e right before a pause cannot be an ezafe: it is the lexical, stressed -e (ه)
    if prepausal and cfg["e_pause"] and len(word) > 1 and word[-1] == "e" and word[-2] not in VOW:
        body = _word_tokens(word[:-1] + ["\0"], dict(cfg, stress=False), False)
        return body.replace("\0", "") + cfg["e_pause"]
    sec = len(word) - 1 if (cfg["e_final"] == "both" and st is not None and word[-1] == "e" and st != len(word) - 1) else None
    n = len(word)
    k = 0
    while k < n:
        p = word[k]
        prev = word[k - 1] if k else None
        nxt = word[k + 1] if k + 1 < n else None
        if p in VOW:
            if k == st:
                # English primary stress lengthens a lot: only the long vowels may take it
                out.append("ˈ" if p in LONG else cfg["stress_short"])
            elif k == sec:
                out.append("ˌ")
            elif cfg["sec_all"] == "all" or (cfg["sec_all"] == "content" and st is not None):
                # Persian does not reduce unstressed vowels: every vowel gets secondary stress
                out.append("ˌ")
            if p == "e" and nxt == "j" and (k + 2 >= n or word[k + 2] not in VOW):
                out.append("eɪ"); k += 1   # the diphthong ej is English "ay"
            else:
                out.append({"æ": cfg["a"], "e": cfg["e"], "o": cfg["o"], "ɒ": cfg["aa"], "i": cfg["i"], "u": cfg["u"]}[p])
        elif p == "ʔ":
            if k != 0:                      # word-initial ʔ: the vowel onset is enough
                out.append(cfg["glottal"])
        elif p in ("ɾ", "r"):
            if nxt in ("ɾ", "r"):
                out.append(cfg["trill"]); k += 1
            elif p == "r":
                out.append(cfg["trill"])
            elif nxt in VOW:
                out.append(cfg["r"])
            else:
                out.append(cfg["r_coda"])
        elif p == "ɢ":
            out.append(cfg["gh_v"] if (prev in VOW and nxt in VOW) else cfg["gh_c"])
        elif p == "x":
            out.append(cfg["x"] if nxt in VOW else cfg["x_coda"])
        # Persian t/d are never flapped: after a vowel, hold the closure (two tokens) unless the next
        # vowel carries a real primary stress (where English does not flap anyway)
        elif p == "t" and prev in VOW and nxt in VOW and not (k + 1 == st and nxt in LONG):
            out.append(cfg["t_iv"])
        elif p == "d" and prev in VOW and (nxt is None or nxt in VOW) and not (k + 1 == st and nxt in LONG):
            out.append(cfg["d_iv"])
        elif p == "g":
            out.append("ɡ")
        elif p == "tʃ":
            out.append("tʃ")
        elif p == "dʒ":
            out.append("dʒ")
        elif p == "h":
            out.append("h" if (nxt in VOW or nxt == "\0") else cfg["h_coda"])
        else:
            out.append(p)                   # p b t d k f v s z ʃ ʒ m n l j and the "\0" marker
        k += 1
    return "".join(out)


def to_symbols(phonemes, cfg=CFG):
    """Persian phoneme list -> string of model symbols (one character = one token)."""
    words, cur = [], []
    for p in phonemes:
        if p == " " or p in (".", ",", "?", "!"):
            if cur:
                words.append(cur); cur = []
            words.append(p)
        else:
            cur.append(p)
    if cur:
        words.append(cur)
    parts = []
    for j, w in enumerate(words):
        if isinstance(w, str):
            parts.append(w)
        else:
            rest = [x for x in words[j + 1:] if x != " "]
            parts.append(_word_tokens(w, cfg, prepausal=(not rest or isinstance(rest[0], str))))
    s = "".join(parts)
    if cfg["first_primary"]:
        # the English prosody model squeezes an utterance-initial syllable with secondary stress
        # into 1-frame phones; a primary mark on the first vowel restores normal durations
        a, b = s.find("ˌ"), s.find("ˈ")
        sp = s.find(" ")
        if a != -1 and (b == -1 or a < b) and (sp == -1 or a < sp):
            s = s[:a] + "ˈ" + s[a + 1:]
    s = cfg["lead"] + s
    if cfg["final_dot"] and s.strip() and s.rstrip()[-1] not in ".?!":
        s = s.rstrip() + "."
    return s or "."


def edit(state, vocab):
    state = dict(state)
    vocab = dict(vocab)
    for which, key in ((1, "bert.embeddings.word_embeddings.weight"), (0, "text_encoder.embedding.weight")):
        old = state[key]
        tab = np.array(old, copy=True)
        for sym, mixes in ROWS.items():
            tab[vocab[sym]] = sum(w * old[vocab[src]] for src, w in mixes[which].items()).astype(tab.dtype)
        state[key] = tab

    def phoneme_map(phonemes):
        return [vocab[c] for c in to_symbols(list(phonemes), CFG)]

    return state, vocab, phoneme_map
