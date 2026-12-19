"""Analysis lab (not part of the deliverable): load the model once, poke unused rows in place, synth."""
import json, sys
from pathlib import Path
import numpy as np, torch, soundfile as sf
sys.path.insert(0, str(Path(__file__).parent / "tools"))
import kokoro_ws as K
from spectro import mel as melspec

BK, TK = "bert.embeddings.word_embeddings.weight", "text_encoder.embedding.weight"

class Lab:
    def __init__(self, extra=0, edit=None):
        self.state, self.vocab = K.load_state()
        self.pmap = None
        if edit:
            self.state, self.vocab, self.pmap = K.load_edit(edit)(self.state, dict(self.vocab))
        for i in range(extra):
            self.vocab[f"<x{i}>"] = K.n_rows(self.vocab)
            for k in (BK, TK):
                self.state[k] = np.concatenate([self.state[k], np.zeros((1, self.state[k].shape[1]), np.float32)])
        self.m, self.voice = K.build(self.state, self.vocab)
        self.B = self.m.bert.embeddings.word_embeddings.weight.data
        self.T = self.m.text_encoder.embedding.weight.data
        self.B0, self.T0 = self.B.clone(), self.T.clone()
    def row(self, sym):
        i = self.vocab[sym]; return self.B0[i].clone(), self.T0[i].clone()
    def set(self, sym, b, t):
        i = self.vocab[sym]; self.B[i] = b; self.T[i] = t
    def say(self, toks, out=None):
        ids = [self.vocab[c] if isinstance(c, str) else int(c) for c in toks]
        audio, dur = K.synth(self.m, self.voice, ids)
        if out: sf.write(out, audio, 24000)
        return audio, dur
    def segs(self, toks, out=None):
        """returns audio, list of (tok, start_sample, end_sample)"""
        audio, dur = self.say(toks, out)
        spf = len(audio) / (dur.sum() + self._pad(toks))
        return audio, dur, spf
    def _pad(self, toks):
        return 0

def seg_audio(audio, dur, idx, total_frames=None):
    """slice of audio for token idx assuming 600 samples per frame, with leading pad token frames unknown"""
    raise NotImplementedError

def spectrum(x, sr=24000):
    """long-term average power spectrum in dB over 0..12k in 250 Hz bands"""
    if len(x) < 512: x = np.pad(x, (0, 512 - len(x)))
    w = np.hanning(512); hops = range(0, len(x) - 511, 128)
    P = np.mean([np.abs(np.fft.rfft(x[h:h+512] * w))**2 for h in hops], 0)
    f = np.fft.rfftfreq(512, 1/sr)
    bands = np.arange(0, 12000, 500)
    return np.array([10*np.log10(P[(f >= b) & (f < b+500)].mean() + 1e-12) for b in bands])

def synth_full(L, toks, out=None):
    """like K.synth but returns durations including the two pad tokens; 600 samples per frame."""
    K._espeak()
    from kokoro019.kokoro import length_to_mask
    m, voice = L.m, L.voice
    tokens = [L.vocab[c] if isinstance(c, str) else int(c) for c in toks]
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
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
    audio = audio.float().cpu().numpy(); dur = dur[0].cpu().numpy()
    if out: sf.write(out, audio, 24000)
    return audio, dur, f0[0].cpu().numpy(), n[0].cpu().numpy()

def tokseg(audio, dur, i):
    """audio of token i (0-based in the user token list)"""
    cs = np.concatenate([[0], np.cumsum(dur)]) * 600
    return audio[int(cs[i + 1]):int(cs[i + 2])]

def describe(x, sr=24000):
    """dict of simple acoustic numbers for a segment"""
    if len(x) < 600: x = np.pad(x, (0, 600 - len(x)))
    fr = [x[i:i+240] for i in range(0, len(x) - 239, 120)]
    e = np.array([10*np.log10(np.mean(f**2) + 1e-10) for f in fr])
    P = np.abs(np.fft.rfft(x * np.hanning(len(x))))**2
    f = np.fft.rfftfreq(len(x), 1/sr)
    tot = P.sum() + 1e-12
    cen = (P * f).sum() / tot
    low = P[f < 500].sum() / tot
    b = lambda lo, hi: 10*np.log10(P[(f >= lo) & (f < hi)].sum() / tot + 1e-9)
    # periodicity: max normalized autocorr 2.5..12 ms
    y = x - x.mean(); ac = np.correlate(y, y, "full")[len(y)-1:]; ac = ac / (ac[0] + 1e-12)
    per = ac[60:300].max() if len(ac) > 300 else 0
    return dict(ms=round(len(x)/24, 0), rms=round(float(e.mean()), 1), emin=round(float(e.min()), 1), emax=round(float(e.max()), 1),
                cen=int(cen), low=round(float(low), 2), per=round(float(per), 2),
                b05_15=round(b(500, 1500), 1), b15_3=round(b(1500, 3000), 1), b3_5=round(b(3000, 5000), 1), b5_12=round(b(5000, 12000), 1))

def panel(items, out, width=9):
    """items: list of (title, audio, dur, toks). Draw mel with token boundaries."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = len(items); cols = 2 if n > 3 else 1; rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, 2.6 * rows), squeeze=False)
    for ax, (title, a, d, toks) in zip(axes.ravel(), items):
        M = melspec(a, 24000)
        ax.imshow(M, origin="lower", aspect="auto", cmap="magma", vmin=-9, vmax=3)
        cs = np.cumsum(d) * 600 / 256
        for j, c in enumerate(cs[:-1]):
            ax.axvline(c, color="w", lw=0.5)
            if j < len(toks): ax.text(c + 0.3, 74, toks[j], color="cyan", fontsize=9)
        ax.set_title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(out, dpi=70); plt.close()

def panel2(items, out, width=13, h=2.4):
    """one row per item, cropped to the non-pad tokens, token labels at boundaries."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(items), 1, figsize=(width, h * len(items)), squeeze=False)
    for ax, (title, a, d, toks) in zip(axes[:, 0], items):
        M = melspec(a, 24000)
        cs = np.cumsum(d) * 600 / 256
        lo, hi = int(cs[0]) - 4, int(cs[-2]) + 6
        ax.imshow(M[:, max(lo, 0):hi], origin="lower", aspect="auto", cmap="magma", vmin=-9, vmax=3)
        for j, c in enumerate(cs[:-1]):
            ax.axvline(c - max(lo, 0), color="w", lw=0.6)
            if j < len(toks): ax.text(c - max(lo, 0) + 0.3, 72, toks[j], color="cyan", fontsize=11)
        ax.set_title(title, fontsize=9, loc="left", pad=1)
    plt.tight_layout(); plt.savefig(out, dpi=75); plt.close()

def track(a, d, toks, hop=300):
    """print per-12.5ms: token, energy dB, HF(>2.5k) share, 1-3k share, voicing"""
    cs = np.cumsum(d) * 600
    lines = []
    for s in range(int(cs[0]) - 1200, int(cs[-2]) + 1200, hop):
        x = a[max(s - 300, 0):s + 600]
        if len(x) < 900: continue
        j = int(np.searchsorted(cs, s + 150, side="right")) - 1
        tk = toks[j] if 0 <= j < len(toks) else "_"
        P = np.abs(np.fft.rfft(x * np.hanning(len(x))))**2; f = np.fft.rfftfreq(len(x), 1/24000)
        tot = P.sum() + 1e-12
        y = x - x.mean(); ac = np.correlate(y, y, "full")[len(y)-1:]; ac /= ac[0] + 1e-12
        lines.append((tk, 10*np.log10(np.mean(x**2) + 1e-10), P[f > 2500].sum()/tot, P[(f > 1000) & (f < 3000)].sum()/tot, ac[70:330].max(), (P*f).sum()/tot))
    return lines

def show_track(lines):
    print("tok :", " ".join(f"{l[0]:>3s}" for l in lines))
    print("dB  :", " ".join(f"{int(l[1]):3d}" for l in lines))
    print("HF% :", " ".join(f"{int(100*l[2]):3d}" for l in lines))
    print("mid%:", " ".join(f"{int(100*l[3]):3d}" for l in lines))
    print("voi%:", " ".join(f"{int(100*max(l[4],0)):3d}" for l in lines))
    print("cenH:", " ".join(f"{int(l[5]/100):3d}" for l in lines))

LEAD = 1200  # audio leads the nominal token boundaries by ~2 frames

def frames_of(a, d, i0, i1=None, hop=150, margin=2):
    """per-hop features over tokens i0..i1 (inclusive, user indices), with `margin` frames either side"""
    i1 = i0 if i1 is None else i1
    cs = np.concatenate([[0], np.cumsum(d)]) * 600
    s0, s1 = int(cs[i0 + 1]) - LEAD - margin * 600, int(cs[i1 + 2]) - LEAD + margin * 600
    out = []
    for s in range(max(s0, 300), min(s1, len(a) - 600), hop):
        x = a[s - 300:s + 420]
        P = np.abs(np.fft.rfft(x * np.hanning(len(x))))**2; f = np.fft.rfftfreq(len(x), 1/24000)
        tot = P.sum() + 1e-12
        y = x - x.mean(); ac = np.correlate(y, y, "full")[len(y)-1:]; ac /= ac[0] + 1e-12
        out.append((10*np.log10(np.mean(x**2) + 1e-10), ac[70:330].max(), (P*f).sum()/tot,
                    P[(f >= 800) & (f < 2500)].sum()/tot, P[(f >= 2500) & (f < 5000)].sum()/tot, P[f >= 5000].sum()/tot))
    return np.array(out)

def cons_summary(a, d, i0, i1=None):
    F = frames_of(a, d, i0, i1)
    un = F[:, 1] < 0.45
    if un.sum() == 0:
        return f"unvoiced_ms=0  (min dB {F[:,0].min():.0f}, min voi {F[:,1].min():.2f})"
    U = F[un]
    return (f"unvoiced_ms={un.sum()*6.25:4.0f} dB mean {U[:,0].mean():4.0f} min {U[:,0].min():4.0f} max {U[:,0].max():4.0f} "
            f"cen {U[:,2].mean():5.0f}Hz  .8-2.5k {100*U[:,3].mean():3.0f}%  2.5-5k {100*U[:,4].mean():3.0f}%  >5k {100*U[:,5].mean():3.0f}%")

# ---- variant runner built on edit.py ----
import copy, importlib
def split_ipa(s):
    out, i = [], 0
    while i < len(s):
        if s[i:i+2] in ("tʃ", "dʒ"): out.append(s[i:i+2]); i += 2
        else: out.append(s[i]); i += 1
    return out

class PLab:
    """model loaded once; apply edit.py configs in place."""
    def __init__(self):
        import edit as E
        self.E = E
        self.L = Lab()
        self.base_state, self.base_vocab = self.L.state, self.L.vocab
    def cfg(self, **over):
        c = copy.deepcopy(self.E.CFG)
        for k, v in over.items():
            if k == "rows": c["rows"].update(v)
            else: c[k] = v
        return c
    def apply(self, cfg):
        st, vo, pm = self.E.build(self.base_state, self.base_vocab, cfg)
        assert len(vo) == len(self.base_vocab), "lab only supports reuse of existing rows"
        self.L.B.copy_(torch.as_tensor(st[BK])); self.L.T.copy_(torch.as_tensor(st[TK]))
        self.pm, self.inv = pm, {v: k for k, v in vo.items()}
    def say(self, ipa, cfg=None, out=None):
        if cfg is not None: self.apply(cfg)
        ids = self.pm(split_ipa(ipa))
        a, d, f0, n = synth_full(self.L, ids, out)
        return a, d, [self.inv[i] for i in ids]
    def join(self, ipas, out, cfg=None, gap=0.35):
        """synthesize several utterances and write them into one wav with pauses"""
        if cfg is not None: self.apply(cfg)
        parts = []
        for s in ipas:
            a, d, tk = self.say(s)
            cs = np.cumsum(d) * 600
            a = a[max(int(cs[0]) - LEAD - 2400, 0):int(cs[-2]) - LEAD + 4800]
            parts += [a, np.zeros(int(gap * 24000), np.float32)]
        sf.write(out, np.concatenate(parts), 24000)
