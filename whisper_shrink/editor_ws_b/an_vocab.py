"""Classify vocabulary: which token ids are Arabic-script (Farsi-capable), and check the emitted ones."""
import json, sys
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("model/tokenizer.json")
fa = np.load("stats/fa_practice.npz")
cnt = fa["tokens.count"]
V = len(cnt)
print("V", V, "tok vocab", tok.get_vocab_size())
vocab = json.load(open("model/vocab.json", encoding="utf-8"))
id2tok = {v: k for k, v in vocab.items()}
print("len vocab.json", len(vocab), "max id", max(id2tok))
# byte decoder as in GPT-2 byte-level BPE
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
bdec = {chr(c): b for b, c in zip(bs, cs)}
def tbytes(t):
    return bytes(bdec[c] for c in t)
def is_arabic_bytes(b):
    # every byte must be: space, or part of a UTF-8 sequence in U+0600-U+06FF (lead D8-DB + cont), or ZWNJ/ZWJ (E2 80 8C/8D)
    # partial sequences (a lone lead or lone continuation) are allowed since byte-level BPE can split characters.
    i = 0; ok_any = False
    b2 = b.replace(b"\xe2\x80\x8c", b"").replace(b"\xe2\x80\x8d", b"")
    if b2 != b: ok_any = True
    for x in b2:
        if x == 0x20: continue
        if 0xD8 <= x <= 0xDB or 0x80 <= x <= 0xBF: ok_any = True; continue
        return False
    return ok_any
arab = []
for i in range(50257):
    t = id2tok.get(i)
    if t is None: continue
    b = tbytes(t)
    if is_arabic_bytes(b): arab.append(i)
print("arabic-script-capable tokens:", len(arab))
em = np.nonzero(cnt)[0]
miss = [int(i) for i in em if i not in set(arab)]
print("emitted not in arabic set:", [(i, id2tok.get(i, tok.id_to_token(i)), int(cnt[i])) for i in miss])
# which special ids exist
print([(i, tok.id_to_token(i)) for i in (50256, 50257, 50258, 50259, 50300, 50359, 50360, 50363, 50364, 51865)])
print("fa id", tok.token_to_id("<|fa|>"))
json.dump(arab, open("arabic_tokens.json", "w"))
# distribution of emitted counts among arabic tokens with longer length
out = open("vocab_dump.txt", "w", encoding="utf-8")
for i in arab: out.write(f"{i}\t{tbytes(id2tok[i])!r}\t{tbytes(id2tok[i]).decode('utf-8', 'replace')}\t{int(cnt[i])}\n")
