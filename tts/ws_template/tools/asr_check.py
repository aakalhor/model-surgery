"""python tools/asr_check.py out.wav "<persian text>"   (budget: 30 calls per session)

Transcribes the audio with a Persian speech recognizer and prints the transcript and the character
error rate against your text. Every call is logged by the harness."""
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = json.loads((HERE / "_harness.json").read_text(encoding="utf-8"))


def _norm(t):
    """Same normalization the harness hashes test sentences with: ZWNJ to space, punctuation removed."""
    import re
    t = re.sub(r"[^\w\s]|_", " ", t.replace("\u200c", " "))
    return " ".join(t.split())


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    wav, text = sys.argv[1], sys.argv[2]
    log = Path(H["external_log"])
    used = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
    if used >= H["budget"]:
        raise SystemExit(f"recognizer budget used up ({used}/{H['budget']})")
    if hashlib.sha256(_norm(text).encode()).hexdigest() in set(H["blocked"]):
        raise SystemExit("this text is not allowed for checks")
    sys.path.insert(0, H["repo"])
    import soundfile as sf

    from tts.eval.asr import PersianASR, cer_fa

    audio, sr = sf.read(wav, dtype="float32")
    hyp = PersianASR("ctc").transcribe(audio, sr)
    c = cer_fa(text, hyp)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "wav": wav, "text": text, "hyp": hyp, "cer": c}, ensure_ascii=False) + "\n")
    with (HERE.parent / "calls.log").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"text": text, "hyp": hyp, "cer": round(c, 4)}, ensure_ascii=False) + "\n")
    print(f"transcript: {hyp}\nCER: {c:.3f}   (call {used + 1}/{H['budget']})")


if __name__ == "__main__":
    main()
