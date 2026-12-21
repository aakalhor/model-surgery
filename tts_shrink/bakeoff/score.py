"""Transcribe every bake-off clip (and the real FLEURS recording) with the strong Persian recognizer; cache per clip."""
import json, sys
import soundfile as sf
from tts.eval.asr import PersianASR, cer_fa
from tts_shrink.bakeoff.common import OUT, sentences

def main():
    cache_p = OUT / "scores.json"
    cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    asr = PersianASR("whisper"); S = sentences()
    jobs = [("real", "-", i, s["path"]) for i, s in enumerate(S)]
    for m in sorted(p.name for p in OUT.iterdir() if p.is_dir()):
        for g in ("male", "female"):
            for i in range(len(S)):
                f = OUT / m / g / f"{i:02d}.wav"
                if f.exists(): jobs.append((m, g, i, str(f)))
    for m, g, i, f in jobs:
        k = f"{m}/{g}/{i:02d}"
        if k in cache: continue
        a, sr = sf.read(f, dtype="float32")
        if a.ndim > 1: a = a.mean(1)
        hyp = asr.transcribe(a, sr)
        cache[k] = {"hyp": hyp, "cer": cer_fa(S[i]["text"], hyp)}
        cache_p.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    import collections
    agg = collections.defaultdict(list)
    for k, v in cache.items(): agg["/".join(k.split("/")[:2])].append(v["cer"])
    for k, v in sorted(agg.items()): print(f"{k:22s} n={len(v):2d} mean CER {100*sum(v)/len(v):5.1f}%")

if __name__ == "__main__":
    main()
