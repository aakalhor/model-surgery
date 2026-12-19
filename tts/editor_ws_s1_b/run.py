"""run.py out.wav 'ipa' [key=val ...]  -- several 'ipa' separated by | are concatenated with 0.4 s silence.
   key=val overrides edit.CFG; variants separated by ';;' in a cfg arg -> not supported, use multiple runs."""
import sys, json, importlib.util
import numpy as np, soundfile as sf
import lab
sys.path.insert(0, "tools")
from synth import split_ipa
import kokoro_ws as K

def load_mod():
    spec = importlib.util.spec_from_file_location("user_edit", "edit.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

_m = {}
def synth_variant(ipa, over, mod=None):
    mod = mod or load_mod()
    for k in list(over):
        if k.startswith("row"):
            mod.ROWS[k[3:]] = tuple({p.split(":")[0]: float(p.split(":")[1]) for p in part.split("+")} for part in over.pop(k).split("/"))
    mod.CFG.update(over)
    state, vocab = K.load_state()
    state, vocab, pmap = mod.edit(state, dict(vocab))
    if "one" not in _m: _m["one"] = K.build(state, vocab)
    m, voice = _m["one"]
    import torch
    with torch.no_grad():
        m.bert.embeddings.word_embeddings.weight.copy_(torch.as_tensor(state["bert.embeddings.word_embeddings.weight"]))
        m.text_encoder.embedding.weight.copy_(torch.as_tensor(state["text_encoder.embedding.weight"]))
    toks = pmap(split_ipa(ipa))
    inv = {v: k for k, v in vocab.items()}
    audio, dur = K.synth(m, voice, toks)
    return audio, "".join(inv[t] for t in toks), dur

if __name__ == "__main__":
    out = sys.argv[1]; ipas = sys.argv[2].split("|")
    variants = [dict(kv.split("=") for kv in a.split(",") if kv) for a in sys.argv[3:]] or [{}]
    chunks = []
    for v in variants:
        v = {k: (val == "True" if val in ("True", "False") else val) for k, val in v.items()}
        for ipa in ipas:
            a, sym, dur = synth_variant(ipa.strip(), v)
            print(v, sym, "%.2fs" % (len(a) / 24000))
            chunks += [a, np.zeros(9600, dtype=np.float32)]
    sf.write(out, np.concatenate(chunks), 24000)
