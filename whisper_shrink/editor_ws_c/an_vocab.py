"""Classify vocabulary: which tokens can a Farsi transcript need?"""
import json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
v = json.load(open("model/vocab.json", encoding="utf-8"))
added = json.load(open("model/added_tokens.json", encoding="utf-8"))
print("vocab.json", len(v), "max id", max(v.values()), "added", len(added), min(added.values()), max(added.values()))
# GPT-2 byte<->unicode table
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
u2b = {chr(c): b for b, c in zip(bs, cs)}
id2bytes = {}
for t, i in v.items():
    if i < 50257:
        try: id2bytes[i] = bytes(u2b[c] for c in t)
        except KeyError: pass
print("byte-decodable ids", len(id2bytes))
def cls(b):
    """arabic: every byte is part of Arabic-block / ZWNJ utf-8 or space"""
    s = b.decode("utf-8", errors="replace")
    kinds = set()
    for ch in s:
        o = ord(ch)
        if ch == " ": kinds.add("sp")
        elif 0x600 <= o <= 0x6FF or o in (0x200C, 0x200D) or 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF: kinds.add("ar")
        elif ch.isdigit(): kinds.add("dig")
        elif o < 128 and not ch.isalpha(): kinds.add("punct")
        elif o < 128: kinds.add("latin")
        elif ch == "\ufffd": kinds.add("partial")
        else: kinds.add("other")
    return kinds
c = np.load("stats/fa_practice.npz")["tokens.count"]
from collections import Counter
cnt = Counter(); emitted = Counter()
for i, b in id2bytes.items():
    k = "+".join(sorted(cls(b)))
    cnt[k] += 1
    if c[i] > 0: emitted[k] += int(c[i])
for k, n_ in cnt.most_common(40): print(f"{k:30s} {n_:6d}  emitted {emitted.get(k,0)}")
print("emitted special:", [(int(i), int(c[i])) for i in np.nonzero(c)[0] if i >= 50257])
print("emitted non-arabic:", [(int(i), id2bytes[int(i)], int(c[i])) for i in np.nonzero(c)[0] if i < 50257 and "ar" not in cls(id2bytes[int(i)])])
print("fa id", added.get("<|fa|>"), added.get("<|transcribe|>"), added.get("<|notimestamps|>"), added.get("<|startoftranscript|>"), added.get("<|endoftext|>"), v.get("<|endoftext|>"))
# partial tokens: show a few
part = [(i, b) for i, b in id2bytes.items() if "partial" in cls(b)]
print("partial count", len(part), part[:40])
