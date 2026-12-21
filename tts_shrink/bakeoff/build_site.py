"""Copy every generated clip + scores into site/ and write data.json for the listening page."""
import json, shutil
from pathlib import Path
from tts_shrink.bakeoff.common import OUT, sentences

SITE = Path(__file__).parent / "site"
MODELS = [("real", "Real person (FLEURS recording)"),
          ("seamless", "SeamlessM4T v2"), ("omnivoice", "OmniVoice"), ("voxtream", "VoXtream3"),
          ("moss_fa", "MOSS-TTS-Nano-Persian (Persian-only reference)"), ("pocket_fa", "pocket-tts-farsi-v2 (Persian-only reference)")]

def main():
    S = sentences(); sc = json.loads((OUT / "scores.json").read_text(encoding="utf-8"))
    (SITE / "a").mkdir(parents=True, exist_ok=True)
    models, sents = [], [{"i": i, "text": s["text"], "clips": {}} for i, s in enumerate(S)]
    for key, nm in MODELS:
        voices = [("-", None)] if key == "real" else [("male", "male voice"), ("female", "female voice")]
        for g, gn in voices:
            mk = key if g == "-" else f"{key}_{g}"
            have = 0
            for i, s in enumerate(S):
                k = f"{key}/{g}/{i:02d}"
                if k not in sc: continue
                src = s["path"] if key == "real" else OUT / key / g / f"{i:02d}.wav"
                dst = SITE / "a" / f"{mk}_{i:02d}.wav"
                if not dst.exists(): shutil.copy(src, dst)
                sents[i]["clips"][mk] = {"f": f"a/{mk}_{i:02d}.wav", "hyp": sc[k]["hyp"], "cer": round(sc[k]["cer"], 4)}
                have += 1
            models.append({"key": mk, "name": nm if gn is None else f"{nm}, {gn}", **({"ref": True} if key == "real" else {}), **({} if have else {"pending": True})})
    (SITE / "data.json").write_text(json.dumps({"models": models, "sentences": sents}, ensure_ascii=False), encoding="utf-8")
    print([(m["key"], not m.get("pending")) for m in models])

if __name__ == "__main__":
    main()
