"""Build a Stage 1 editor workspace: tts/editor_ws_s1_<run>/ (weights are gitignored)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

TTS = Path(__file__).resolve().parent
ROOT = TTS.parent
TEMPLATE = TTS / "ws_template"
ASR_BUDGET = 30
CALL_LOGS = TTS / "out" / "asr_calls"


def _norm(t: str) -> str:
    """Must match ws_template/tools/asr_check.py: ZWNJ to space, punctuation removed, spaces collapsed."""
    import re
    t = re.sub(r"[^\w\s]|_", " ", t.replace("\u200c", " "))
    return " ".join(t.split())


def make_ws(run: str) -> Path:
    import soundfile as sf

    from tts.data_mana import load_clip, split_items
    from tts.inventory import editor_english_sentences
    from tts.kokoro_io import english_ipa, load_base, synth, tokens_from_ipa

    ws = TTS / f"editor_ws_s1_{run}"
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(TEMPLATE, ws)
    shutil.copytree(TTS / "kokoro019", ws / "kokoro019", ignore=shutil.ignore_patterns("__pycache__", "SOURCE.md"))
    shutil.copy(TTS / "persian_sound_guide.md", ws / "persian_sound_guide.md")
    shutil.copy(TTS / "artifacts" / "row_audit.json", ws / "row_audit.json")

    base = load_base()
    (ws / "weights").mkdir()
    np.savez(ws / "weights" / "state.npz", **base.model_state())
    (ws / "weights" / "vocab.json").write_text(json.dumps(base.vocab, ensure_ascii=False, indent=0), encoding="utf-8")
    np.save(ws / "weights" / "voice.npy", base.voice.cpu().numpy())

    spectro = _spectro_png
    (ws / "dev").mkdir()
    dev = []
    for it in split_items("dev"):
        a = load_clip(it["id"], 24000)
        sf.write(ws / "dev" / f"{it['id']}.wav", a, 24000)
        spectro(a, ws / "dev" / f"{it['id']}.png")
        dev.append({"id": it["id"], "text": it["text"], "ipa": it["ipa"], "ipa_str": "".join(it["ipa"])})
    (ws / "dev" / "dev.json").write_text(json.dumps(dev, ensure_ascii=False, indent=1), encoding="utf-8")

    (ws / "english").mkdir()
    eng = []
    for k, s in enumerate(editor_english_sentences()):
        ipa = "".join(english_ipa(s))
        eng.append({"text": s, "ipa": ipa})
        if k < 10:
            out = synth(base, tokens_from_ipa(base, list(ipa)))
            sf.write(ws / "english" / f"en{k:02d}.wav", out.audio, 24000)
            spectro(out.audio, ws / "english" / f"en{k:02d}.png")
    (ws / "english" / "english.json").write_text(json.dumps(eng, ensure_ascii=False, indent=1), encoding="utf-8")

    CALL_LOGS.mkdir(parents=True, exist_ok=True)
    ext = CALL_LOGS / f"{run}.jsonl"
    ext.write_text("", encoding="utf-8")
    blocked = [hashlib.sha256(_norm(it["text"]).encode()).hexdigest() for it in split_items("test")]
    (ws / "tools" / "_harness.json").write_text(json.dumps(
        {"repo": str(ROOT), "external_log": str(ext), "budget": ASR_BUDGET, "blocked": blocked}), encoding="utf-8")
    return ws


def _spectro_png(audio, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tts.kokoro_io import mel_spectrogram

    m = mel_spectrogram(np.asarray(audio, dtype=np.float32))
    plt.figure(figsize=(max(6, m.shape[1] / 40), 3))
    plt.imshow(m, origin="lower", aspect="auto", cmap="magma")
    plt.xlabel("frame (256 samples)")
    plt.ylabel("mel bin")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


if __name__ == "__main__":
    import sys

    print(make_ws(sys.argv[1]))
