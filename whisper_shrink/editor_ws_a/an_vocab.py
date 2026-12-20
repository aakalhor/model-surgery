"""Classify the vocabulary by script (reads model/vocab.json only) and write vocab_keep.json."""
import json, sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
v = json.load(open("model/vocab.json", encoding="utf-8"))
added = json.load(open("model/added_tokens.json", encoding="utf-8"))
print("vocab.json entries", len(v), "max id", max(v.values()), "added", len(added), "min added id", min(added.values()))
# GPT-2 byte<->unicode map
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
cnt = np.load("stats/fa_practice.npz")["tokens.count"]
def tok_bytes(t):
    return bytes(u2b[ch] for ch in t)
def arabic_ok(b):
    """bytes consist only of (possibly partial) Arabic-block UTF-8 (lead D8-DB + continuation), ZWNJ pieces, space"""
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return all(x == 0x20 or 0x80 <= x <= 0xBF or 0xD8 <= x <= 0xDB or x == 0xE2 for x in b) and any(0xD8 <= x <= 0xDB for x in b)
    return len(s.strip()) > 0 and all(ch == " " or "\u0600" <= ch <= "\u06ff" or ch in "\u200c\u200d" for ch in s)
PUNCT = set(" .,!?:;-()\"'%/«»…–—")
def ascii_small(b):
    try: s = b.decode("ascii")
    except UnicodeDecodeError: return False
    core = s.strip()
    if all(ch in PUNCT for ch in s): return True
    if core.isdigit(): return True
    return core.isalpha() and len(core) <= 2
keep = {}
for t, i in v.items():
    if i >= 50257: continue
    b = tok_bytes(t)
    if i < 256 or len(b) == 1: keep[i] = "byte"
    elif arabic_ok(b): keep[i] = "arabic"
    elif ascii_small(b): keep[i] = "ascii"
    else:
        try:
            s = b.decode("utf-8")
            if all(ch in PUNCT or ch in "«»،؛؟…–—\u200c" for ch in s): keep[i] = "punct"
        except UnicodeDecodeError: pass
from collections import Counter
print(Counter(keep.values()))
emitted = np.nonzero(cnt)[0]
miss = [int(i) for i in emitted if i not in keep and i < 50257]
inv = {i: t for t, i in v.items()}
print("emitted tokens not covered by rule:", [(i, tok_bytes(inv[i]).decode("utf-8", "replace"), int(cnt[i])) for i in miss])
print("emitted specials:", [(int(i), int(cnt[i])) for i in emitted if i >= 50257])
ids = sorted(set(keep) | set(miss) | set(range(50257, 51866)))
print("kept ids", len(ids), "params", len(ids) * 1280)
# variant without any Latin letter (used only for the 0.33 / 0.25 plans, whose broken decoders otherwise loop on "z")
has_latin = {i for t, i in v.items() if i < 50257 and any(65 <= x <= 90 or 97 <= x <= 122 for x in tok_bytes(t))}
ids_nolatin = [i for i in ids if i not in has_latin]
print("kept ids without Latin letters", len(ids_nolatin))
json.dump({"ids": ids, "ids_nolatin": ids_nolatin, "kinds": {str(k): keep[k] for k in keep}}, open("vocab_keep.json", "w"))
# sample
import random; random.seed(0)
ar = [i for i, k in keep.items() if k == "arabic"]
print("sample arabic:", [tok_bytes(inv[i]).decode("utf-8", "replace") for i in random.sample(ar, 40)])
print("ascii kept:", sum(1 for k in keep.values() if k == "ascii"))
