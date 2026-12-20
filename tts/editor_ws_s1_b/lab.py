"""Analysis helpers (not part of the deliverable). Loads the model once."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent / "tools"))
import kokoro_ws as K
import soundfile as sf

_cache = {}
def model(edit=None):
    key = edit
    if key not in _cache:
        state, vocab = K.load_state()
        pmap = None
        if edit:
            state, vocab, pmap = K.load_edit(edit)(state, dict(vocab))
        m, voice = K.build(state, vocab)
        _cache[key] = (m, voice, vocab, pmap, state)
    return _cache[key]

def say(sym, edit=None, wav=None):
    m, voice, vocab, pmap, _ = model(edit)
    toks = [vocab[c] for c in sym]
    audio, dur = K.synth(m, voice, toks)
    if wav: sf.write(wav, audio, 24000)
    return audio, dur

def say_tokens(toks, m, voice):
    return K.synth(m, voice, toks)

def segs(audio, dur):
    """per-token audio slices; frame size inferred"""
    fs = len(audio) / (dur.sum() + 2)  # approx, bos/eos take >=1 frame each
    return fs

def feats(x, sr=24000):
    if len(x) < 256: x = np.pad(x, (0, 256 - len(x)))
    w = x * np.hanning(len(x))
    S = np.abs(np.fft.rfft(w, 4096)) ** 2
    f = np.fft.rfftfreq(4096, 1 / sr)
    tot = S.sum() + 1e-12
    cen = (S * f).sum() / tot
    bands = [(0, 500), (500, 1500), (1500, 3000), (3000, 5000), (5000, 8000), (8000, 12000)]
    b = [10 * np.log10(S[(f >= lo) & (f < hi)].sum() / tot + 1e-9) for lo, hi in bands]
    rms = 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
    # periodicity
    y = x - x.mean()
    ac = np.correlate(y, y, "full")[len(y) - 1:]
    lo, hi = sr // 400, sr // 70
    per = ac[lo:hi].max() / (ac[0] + 1e-12) if len(ac) > hi else 0
    return rms, cen, per, b

import torch
def synth_full(toks, edit=None):
    """like K.synth but returns durations incl. bos/eos"""
    m, voice, vocab, pmap, _ = model(edit)
    torch.manual_seed(0)
    K._espeak()
    from kokoro019.kokoro import length_to_mask
    DEV = K.DEV
    with torch.no_grad():
        ref = voice[len(toks)]
        t = torch.LongTensor([[0, *toks, 0]]).to(DEV)
        L = torch.LongTensor([t.shape[-1]]).to(DEV)
        mask = length_to_mask(L).to(DEV)
        d_en = m.bert_encoder(m.bert(t, attention_mask=(~mask).int())).transpose(-1, -2)
        s = ref[:, 128:]
        d = m.predictor.text_encoder(d_en, s, L, mask)
        x, _ = m.predictor.lstm(d)
        dur = torch.round(torch.sigmoid(m.predictor.duration_proj(x)).sum(-1)).clamp(min=1).long()
        aln = torch.zeros(L.item(), dur.sum().item(), device=DEV)
        c = 0
        for i in range(aln.size(0)):
            aln[i, c:c + dur[0, i].item()] = 1
            c += dur[0, i].item()
        f0, n = m.predictor.F0Ntrain(d.transpose(-1, -2) @ aln[None], s)
        audio = m.decoder(m.text_encoder(t, L, mask) @ aln[None], f0, n, ref[:, :128]).squeeze()
    global LASTN; LASTN = n[0].cpu().numpy()
    return audio.float().cpu().numpy(), dur[0].cpu().numpy(), f0[0].cpu().numpy()

def tok_feats(sym, idx, edit=None, toks=None):
    m, voice, vocab, pmap, _ = model(edit)
    if toks is None: toks = [vocab[c] for c in sym]
    au, dur, f0 = synth_full(toks, edit)
    st = int((dur[:idx + 1].sum() - 2.5) * 600); en = st + dur[idx + 1] * 600
    return feats(au[st:en]), dur[idx + 1], au, dur, f0

def setrow(i, bert_vec=None, te_vec=None, edit=None):
    m = model(edit)[0]
    with torch.no_grad():
        if bert_vec is not None: m.bert.embeddings.word_embeddings.weight[i] = torch.as_tensor(bert_vec)
        if te_vec is not None: m.text_encoder.embedding.weight[i] = torch.as_tensor(te_vec)

def formants(x, sr=24000, order=14):
    from scipy.signal import resample_poly, lfilter
    x = resample_poly(x, 11000, sr) if sr != 11000 else x
    sr = 11000
    x = np.append(x[0], x[1:] - 0.97 * x[:-1]) * np.hamming(len(x))
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    # Levinson-Durbin
    a = np.zeros(order + 1); a[0] = 1; e = r[0] + 1e-9
    for i in range(1, order + 1):
        k = -(r[i] + np.dot(a[1:i], r[i - 1:0:-1])) / e
        a[1:i] = a[1:i] + k * a[i - 1:0:-1]; a[i] = k; e *= (1 - k * k)
    rts = [z for z in np.roots(a) if z.imag > 0.01]
    fb = sorted((np.angle(z) * sr / (2 * np.pi), -sr / np.pi * np.log(abs(z))) for z in rts)
    return [round(f) for f, bw in fb if f > 200 and bw < 500][:3]
