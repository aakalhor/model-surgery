"""sanity: only unused rows changed, map is total and deterministic"""
import json, sys, numpy as np
sys.path.insert(0, "tools")
import kokoro_ws as K
state, vocab = K.load_state()
ns, nv, pm = K.load_edit("edit.py")(dict(state), dict(vocab))
audit = {r["index"]: r for r in json.load(open("row_audit.json", encoding="utf-8"))}
for k in state:
    if k not in ("bert.embeddings.word_embeddings.weight", "text_encoder.embedding.weight"):
        assert ns[k] is state[k] or np.array_equal(ns[k], state[k]), k
    else:
        ch = np.where(np.any(ns[k][:len(state[k])] != state[k], axis=1))[0]
        print(k, "changed rows:", [(int(i), audit[int(i)]["symbol"], audit[int(i)]["english_count"]) for i in ch], "shape", ns[k].shape)
        assert all(audit[int(i)]["english_count"] == 0 for i in ch)
assert nv == vocab or len(nv) >= len(vocab)
inv = {v: k for k, v in nv.items()}
allp = "p b t d k g ʔ ɢ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ r j æ e o ɒ i u".split() + [" ", ".", ",", "?", "!"]
ids = pm(allp); assert all(0 <= i <= max(nv.values()) for i in ids); print("all phonemes ->", "".join(inv[i] for i in ids))
from synth import split_ipa
for s in ["bætʃtʃehɒ dæɾ kutʃe bɒ tup bɒzi mikæɾdænd.", "ʔɒjɒ ʃomɒ ketɒb ɾɒ xɒndid?", "tʃeɾɒ næjɒmædi?", "dæɾɾe ʔotɒɢe ɢæɾɒɾ tehɾɒn tæhsil xejli", "ʔ", "", "r ɾ ɾ ɾ ɢ"]:
    a = pm(split_ipa(s)); assert a == pm(split_ipa(s)); print(repr(s), "->", "".join(inv[i] for i in a))
