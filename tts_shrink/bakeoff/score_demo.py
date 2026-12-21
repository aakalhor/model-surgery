"""Transcribe the Farsi demo clips with the strong Persian recognizer (clips over 28 s are cut at the quietest
point near each 25 s mark, since Whisper hears 30 s at a time)."""
import json
import numpy as np, soundfile as sf
from tts.eval.asr import PersianASR, cer_fa
from tts_shrink.bakeoff.common import OUT

D = OUT / "vox_demo"; meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
asr = PersianASR("whisper")

def pieces(a, sr):
    out, s = [], 0
    while len(a) - s > 28 * sr:
        lo, hi = s + 20 * sr, s + 27 * sr; w = int(0.05 * sr)
        e = [np.abs(a[i:i + w]).mean() for i in range(lo, hi, w)]
        cut = lo + int(np.argmin(e)) * w; out.append(a[s:cut]); s = cut
    return out + [a[s:]]

for k, v in meta.items():
    if "error" in v or v.get("lang") != "fa" or "hyp" in v: continue
    if v.get("text") is None: v["text"] = meta["fa_basic"]["text"]  # streamed word by word: same sentence
    a, sr = sf.read(D / f"{k}.wav")
    v["hyp"] = " ".join(asr.transcribe(p.astype(np.float32), sr) for p in pieces(a, sr))
    if k != "switch": v["cer"] = round(cer_fa(v["text"], v["hyp"]), 4)
    print(k, v.get("cer"), flush=True)
(D / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
