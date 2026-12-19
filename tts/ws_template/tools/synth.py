"""python tools/synth.py "<ipa>" out.wav [--edit edit.py]   |   python tools/synth.py --english "<text>" out.wav

Writes out.wav (24 kHz), out.mel.png and out.dur.json (frames per token, 1 frame = 300 samples)."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

import kokoro_ws as K

MULTI = ("tʃ", "dʒ")


def split_ipa(s):
    out, i = [], 0
    while i < len(s):
        if s[i:i + 2] in MULTI:
            out.append(s[i:i + 2])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return out


def mel_png(audio, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    x = torch.as_tensor(audio)
    spec = torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs()
    freqs = np.linspace(0, 12000, 513)
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    pts = 700 * (10 ** (np.linspace(0, mel(12000), 82) / 2595) - 1)
    fb = np.stack([np.clip(np.minimum((freqs - pts[i]) / (pts[i + 1] - pts[i]),
                                      (pts[i + 2] - freqs) / (pts[i + 2] - pts[i + 1])), 0, None) for i in range(80)])
    m = np.log(np.clip(fb @ spec.numpy(), 1e-5, None))
    plt.figure(figsize=(max(6, m.shape[1] / 40), 3))
    plt.imshow(m, origin="lower", aspect="auto", cmap="magma")
    plt.xlabel("frame (256 samples)")
    plt.ylabel("mel bin")
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ipa_or_text")
    ap.add_argument("out")
    ap.add_argument("--edit")
    ap.add_argument("--english", action="store_true")
    a = ap.parse_args()
    state, vocab = K.load_state()
    if a.english:
        ipa = K.english_ipa(a.ipa_or_text)
        tokens = [vocab[c] for c in ipa if c in vocab]
    elif a.edit:
        state, vocab, pmap = K.load_edit(a.edit)(state, dict(vocab))
        tokens = [int(t) for t in pmap(split_ipa(a.ipa_or_text))]
        bad = [t for t in tokens if not 0 <= t < K.n_rows(vocab)]
        if bad:
            raise SystemExit(f"phoneme_map returned invalid ids {bad}")
    else:
        missing = [c for c in a.ipa_or_text if c not in vocab]
        if missing:
            raise SystemExit(f"not in vocab: {missing}")
        tokens = [vocab[c] for c in a.ipa_or_text]
    m, voice = K.build(state, vocab)
    audio, dur = K.synth(m, voice, tokens)
    out = Path(a.out)
    sf.write(out, audio, 24000)
    mel_png(audio, out.with_suffix(".mel.png"))
    inv = {v: k for k, v in vocab.items()}
    out.with_suffix(".dur.json").write_text(json.dumps(
        [[inv.get(t, str(t)), int(d)] for t, d in zip(tokens, dur)], ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({len(audio) / 24000:.2f} s, {len(tokens)} tokens)")


if __name__ == "__main__":
    main()
