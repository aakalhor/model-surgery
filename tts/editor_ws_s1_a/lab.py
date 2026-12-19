"""Analysis helper (not used by edit.py). Loads the model once per process."""
import sys, json
sys.path.insert(0, 'tools')
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, torch
import kokoro_ws as K

BK = 'bert.embeddings.word_embeddings.weight'
TK = 'text_encoder.embedding.weight'

class Lab:
    def __init__(self, extra=0):
        self.state, self.vocab = K.load_state()
        self.B0 = self.state[BK].copy(); self.T0 = self.state[TK].copy()
        self.m, self.voice = K.build(self.state, self.vocab)
        self.inv = {v: k for k, v in self.vocab.items()}
    def row(self, sym):
        i = self.vocab[sym]; return self.B0[i].copy(), self.T0[i].copy()
    def mix(self, **w):
        """weighted sum of existing rows: mix(k=.5,h=.5)"""
        b = sum(c * self.B0[self.vocab[s]] for s, c in w.items())
        t = sum(c * self.T0[self.vocab[s]] for s, c in w.items())
        return b, t
    def setrow(self, sym, bt):
        i = self.vocab[sym]
        with torch.no_grad():
            self.m.bert.embeddings.word_embeddings.weight[i] = torch.as_tensor(bt[0])
            self.m.text_encoder.embedding.weight[i] = torch.as_tensor(bt[1])
    def say(self, s):
        toks = [self.vocab[c] for c in s] if isinstance(s, str) else list(s)
        a, d = K.synth(self.m, self.voice, toks)
        return a, d

def segs(a, d):
    """split audio by token durations; returns list of arrays"""
    hop = len(a) / d.sum()
    e = np.cumsum(d) * hop
    st = np.concatenate([[0], e[:-1]])
    return [a[int(x):int(y)] for x, y in zip(st, e)], hop

def feat(x, sr=24000):
    """energy dB, spectral centroid Hz, voicing (autocorr peak 70-400Hz), band energies fractions"""
    if len(x) < 256: x = np.pad(x, (0, 256 - len(x)))
    n = 512; fr = [x[i:i + n] for i in range(0, max(1, len(x) - n + 1), 128)]
    if len(fr[0]) < n: fr = [np.pad(fr[0], (0, n - len(fr[0])))]
    F = np.abs(np.fft.rfft(np.stack(fr) * np.hanning(n), axis=1)) ** 2
    P = F.mean(0); f = np.fft.rfftfreq(n, 1 / sr)
    en = 10 * np.log10(np.mean(x ** 2) + 1e-10)
    cen = (P * f).sum() / (P.sum() + 1e-12)
    def band(lo, hi): return P[(f >= lo) & (f < hi)].sum() / (P.sum() + 1e-12)
    xx = x - x.mean(); ac = np.correlate(xx, xx, 'full')[len(xx) - 1:]
    lo, hi = sr // 400, min(sr // 70, len(ac) - 1)
    v = (ac[lo:hi].max() / (ac[0] + 1e-12)) if hi > lo else 0
    # min frame energy relative (closure detection)
    fe = 10 * np.log10(np.array([np.mean(q ** 2) for q in fr]) + 1e-10)
    return dict(en=round(en, 1), cen=int(cen), voi=round(float(v), 2), lo=round(band(0, 500), 2),
                b1=round(band(500, 1500), 2), b2=round(band(1500, 3000), 2), b3=round(band(3000, 5000), 2),
                hi=round(band(5000, 12000), 2), emin=round(fe.min(), 1), emax=round(fe.max(), 1), n=len(x))

def report(L, s, a, d, only=None):
    toks = list(s) if isinstance(s, str) else [L.inv[t] for t in s]
    sg, hop = segs(a, d)
    for i, (t, x) in enumerate(zip(toks, sg)):
        if only is None or t in only:
            print(f"  {i:3d} {t!r:6} d={d[i]:2d} {feat(x)}")

def synth_full(m, voice, tokens):
    """same computation as tools/kokoro_ws.synth, but returns all durations (incl. the two pad tokens) and f0"""
    torch.manual_seed(0)
    K._espeak()
    from kokoro019.kokoro import length_to_mask
    DEV = K.DEV
    with torch.no_grad():
        ref = voice[len(tokens)]
        t = torch.LongTensor([[0, *tokens, 0]]).to(DEV)
        Ln = torch.LongTensor([t.shape[-1]]).to(DEV)
        mask = length_to_mask(Ln).to(DEV)
        d_en = m.bert_encoder(m.bert(t, attention_mask=(~mask).int())).transpose(-1, -2)
        s = ref[:, 128:]
        d = m.predictor.text_encoder(d_en, s, Ln, mask)
        x, _ = m.predictor.lstm(d)
        dur = torch.round(torch.sigmoid(m.predictor.duration_proj(x)).sum(-1)).clamp(min=1).long()
        aln = torch.zeros(Ln.item(), dur.sum().item(), device=DEV)
        c = 0
        for i in range(aln.size(0)):
            aln[i, c:c + dur[0, i].item()] = 1
            c += dur[0, i].item()
        f0, n = m.predictor.F0Ntrain(d.transpose(-1, -2) @ aln[None], s)
        audio = m.decoder(m.text_encoder(t, Ln, mask) @ aln[None], f0, n, ref[:, :128]).squeeze()
    return audio.float().cpu().numpy(), dur[0].cpu().numpy(), f0[0].cpu().numpy()

def say(L, s):
    toks = [L.vocab[c] for c in s] if isinstance(s, str) else list(s)
    a, d, f0 = synth_full(L.m, L.voice, toks)
    hop = len(a) / d.sum()
    e = np.cumsum(d) * hop; st = np.concatenate([[0], e[:-1]])
    sg = [a[int(x):int(y)] for x, y in zip(st, e)][1:-1]
    return a, d[1:-1], sg, f0

def rep(L, s, only=None, idx=None):
    a, d, sg, f0 = say(L, s)
    toks = list(s) if isinstance(s, str) else [L.inv[t] for t in s]
    print(s if isinstance(s, str) else ''.join(toks), f'({len(a)/24000:.2f}s)')
    for i, (t, x) in enumerate(zip(toks, sg)):
        if (only is None or t in only) and (idx is None or i in idx):
            print(f"  {i:3d} {t!r:5} d={d[i]:2d} {feat(x)}")
    return a

def plot(L, items, out, width=14):
    """items: list of token strings/lists; mel with token boundaries"""
    sys.path.insert(0, 'tools')
    import spectro, matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(items), 1, figsize=(width, 2.6 * len(items)), squeeze=False)
    for ax, s in zip(axes[:, 0], items):
        toks = [L.vocab[c] for c in s] if isinstance(s, str) else list(s)
        a, d, f0 = synth_full(L.m, L.voice, toks)
        M = spectro.mel(a, 24000)
        ax.imshow(M, origin='lower', aspect='auto', cmap='magma')
        e = np.cumsum(d) * 600 / 256
        lab = ['$'] + [L.inv[t] for t in toks] + ['$']
        st = 0
        for x, l in zip(e, lab):
            ax.axvline(x, color='w', lw=0.4)
            ax.text((st + x) / 2, 74, l, color='cyan', ha='center', fontsize=9)
            st = x
    plt.tight_layout(); plt.savefig(out, dpi=70); plt.close()

def zoom(audios, out, fmax=8000, width=15, titles=None, marks=None):
    """linear-frequency spectrograms (hop 2.67 ms) of a list of (audio) arrays; x axis in ms"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(audios), 1, figsize=(width, 2.8 * len(audios)), squeeze=False)
    for k, (ax, a) in enumerate(zip(axes[:, 0], audios)):
        x = torch.as_tensor(np.asarray(a, dtype=np.float32))
        S = torch.stft(x, 512, 64, window=torch.hann_window(512), return_complex=True).abs().numpy()
        S = 20 * np.log10(S + 1e-6); nb = int(fmax / 12000 * 257)
        S = S[:nb]; top = S.max()
        ax.imshow(S, origin='lower', aspect='auto', cmap='magma', vmin=top - 70, vmax=top,
                  extent=[0, len(a) / 24, 0, fmax / 1000])
        if titles: ax.set_title(titles[k], fontsize=9, loc='left')
        if marks and marks[k]:
            for t, l in marks[k]:
                ax.axvline(t, color='w', lw=0.4); ax.text(t + 2, fmax / 1000 * 0.9, l, color='cyan', fontsize=10)
        ax.set_xticks(np.arange(0, len(a) / 24, 100))
    plt.tight_layout(); plt.savefig(out, dpi=70); plt.close()

def sayz(L, s):
    """returns audio trimmed of pads and marks (ms,label) per token"""
    toks = [L.vocab[c] for c in s] if isinstance(s, str) else list(s)
    a, d, f0 = synth_full(L.m, L.voice, toks)
    st = np.concatenate([[0], np.cumsum(d)])[:-1] * 25.0
    off = max(0, st[1] - 100)
    marks = [(st[i + 1] - off, L.inv[t]) for i, t in enumerate(toks)]
    end = int((st[-1] + 100) * 24)
    return a[int(off * 24):end], marks

BANDS = [(0, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 6000), (6000, 9000)]
def cons_stats(a, t0, t1):
    """analyse consonant between two vowels inside window [t0,t1] ms: frames (5 ms hop, 20 ms win).
    returns dict: dip = min energy re vowel peak (dB), ndur = ms of frames that are 'noisy' (unvoiced, HF>LF),
    spectrum of the noisy frames in BANDS (dB re strongest band), vdur = ms voiced"""
    sr = 24000; n = 480; hop = 120
    x = a[int(t0 * 24):int(t1 * 24)]
    fr = np.stack([x[i:i + n] for i in range(0, len(x) - n, hop)]) * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, 1024, axis=1)) ** 2; f = np.fft.rfftfreq(1024, 1 / sr)
    E = 10 * np.log10(P.sum(1) + 1e-12)
    lf = P[:, f < 800].sum(1); hf = P[:, f > 1200].sum(1)
    noisy = hf > lf
    bs = np.array([P[noisy][:, (f >= lo) & (f < hi)].sum() for lo, hi in BANDS]) if noisy.any() else np.zeros(len(BANDS))
    bs = 10 * np.log10(bs / (bs.max() + 1e-20) + 1e-6)
    mid = slice(len(E) // 5, -len(E) // 5)
    return dict(dip=round(float(E[mid].min() - E.max()), 1), ndur=int(noisy.sum() * 5),
                nlev=round(float(E[noisy].mean() - E.max()), 1) if noisy.any() else None,
                spec=[int(round(v)) for v in bs])

def formants(x, sr=24000):
    """LPC formants (first 3) of a short vowel chunk"""
    from scipy.signal import resample_poly, lfilter
    y = resample_poly(x, 10000, sr); y = lfilter([1, -0.97], [1], y) * np.hamming(len(y))
    p = 12; r = np.correlate(y, y, 'full')[len(y) - 1:len(y) + p]
    R = np.array([[r[abs(i - j)] for j in range(p)] for i in range(p)])
    a = np.linalg.solve(R + 1e-9 * np.eye(p), r[1:p + 1])
    rts = np.roots(np.concatenate([[1], -a])); rts = rts[np.imag(rts) > 0.01]
    fr = np.angle(rts) * 10000 / 2 / np.pi; bw = -np.log(np.abs(rts)) * 10000 / np.pi
    return [int(v) for v in sorted(fr[(fr > 200) & (bw < 500)])[:3]]

def vowel_track(L, s, vowel_idx):
    """formants at 25%,50%,75%,95% through the voiced stretch that the token index maps to (shifted -60ms)"""
    toks = [L.vocab[c] for c in s]
    a, d, f0 = synth_full(L.m, L.voice, toks)
    st = np.concatenate([[0], np.cumsum(d)]) * 25.0
    t0 = st[vowel_idx + 1] - 50; t1 = st[vowel_idx + 2] - 50 if isinstance(vowel_idx, int) else None
    return a, t0, t1

def use_edit(L, rows=None, cfg=None):
    """load edit.py, optionally override ROWS / CFG, install rows into the live model; returns phoneme_map"""
    import importlib, edit as E
    importlib.reload(E)
    if rows: E.ROWS.update(rows)
    if cfg: E.CFG.update(cfg)
    st, vo, pm = E.edit(L.state, dict(L.vocab))
    with torch.no_grad():
        L.m.bert.embeddings.word_embeddings.weight.copy_(torch.as_tensor(st[BK]))
        L.m.text_encoder.embedding.weight.copy_(torch.as_tensor(st[TK]))
    return pm

def split_ipa(s):
    out, i = [], 0
    while i < len(s):
        if s[i:i + 2] in ('tʃ', 'dʒ'): out.append(s[i:i + 2]); i += 2
        else: out.append(s[i]); i += 1
    return out

def fa(L, pm, ipa, wav=None):
    import soundfile as sf
    toks = pm(split_ipa(ipa))
    a, d, f0 = synth_full(L.m, L.voice, toks)
    if wav: sf.write(wav, a, 24000)
    return a, d, toks

EDGES = [0, 300, 600, 900, 1200, 1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000, 8000]
def noise_spec(a, t0, t1):
    """fine-band spectrum (dB re max band) of the noisy (HF>LF) frames within [t0,t1] ms + dip + noisy ms + level"""
    n = 480; x = a[int(max(t0, 0) * 24):int(t1 * 24)]
    fr = np.stack([x[i:i + n] for i in range(0, len(x) - n, 120)]) * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, 1024, axis=1)) ** 2; f = np.fft.rfftfreq(1024, 1 / 24000)
    E = 10 * np.log10(P.sum(1) + 1e-12)
    noisy = P[:, f > 1200].sum(1) > P[:, f < 800].sum(1)
    if not noisy.any(): return 'no noise'
    Pm = P[noisy].mean(0)
    b = np.array([Pm[(f >= lo) & (f < hi)].mean() for lo, hi in zip(EDGES[:-1], EDGES[1:])])
    mid = slice(len(E) // 5, -len(E) // 5)
    return ' '.join(f'{int(round(v)):4d}' for v in 10 * np.log10(b / b.max())) + \
        f' | dip {E[mid].min() - E.max():5.1f} n {int(noisy.sum() * 5):3d}ms lev {E[noisy].mean() - E.max():5.1f}'
