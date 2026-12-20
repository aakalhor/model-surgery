"""Load Kokoro-82M v0.19 (vendored code in tts/kokoro019) and synthesize from token ids.

State for editing is a flat dict[str, np.ndarray] with keys "<part>.<param>", where part is one of
bert, bert_encoder, predictor, decoder, text_encoder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "data" / "raw" / "kokoro019" / "kokoro-v0_19.pth"
VOICE_NAME = "af_bella"
VOICE = ROOT / "data" / "raw" / "kokoro019" / "voices" / f"{VOICE_NAME}.pt"
PARTS = ("bert", "bert_encoder", "predictor", "decoder", "text_encoder")
TABLE_NAMES = ("bert.embeddings.word_embeddings.weight", "text_encoder.embedding.weight")
MAX_TOKENS = 510
SR = 24000


class UnknownSymbolError(KeyError):
    def __init__(self, symbol: str):
        super().__init__(f"symbol not in model vocab: {symbol!r}")
        self.symbol = symbol

    def __str__(self):
        return self.args[0]


def _espeak_ready():
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())


def _kokoro():
    _espeak_ready()
    from tts.kokoro019 import kokoro

    return kokoro


@dataclass
class Base:
    model: dict  # Munch of the five parts
    vocab: dict[str, int]
    voice: torch.Tensor  # voicepack [511, 1, 256]
    voice_name: str = VOICE_NAME
    table_names: tuple[str, str] = TABLE_NAMES
    sr: int = SR
    device: str = "cuda"
    _rev: dict[int, str] = field(default_factory=dict, repr=False)

    def model_state(self) -> dict[str, np.ndarray]:
        out = {}
        for p in PARTS:
            for k, v in self.model[p].state_dict().items():
                out[f"{p}.{k}"] = v.detach().cpu().numpy().copy()
        return out


@dataclass
class SynthOut:
    audio: np.ndarray  # float32, 24 kHz
    durations: np.ndarray  # frames per token (without the two pad tokens)
    mel: np.ndarray  # 80 x T


def load_base(device: str | None = None) -> Base:
    from tts.kokoro019.models import build_model

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(str(WEIGHTS), device)
    voice = torch.load(VOICE, map_location=device, weights_only=True)
    vocab = dict(_kokoro().VOCAB)
    return Base(model=model, vocab=vocab, voice=voice, device=device)


def n_rows(vocab: dict[str, int]) -> int:
    """Token-table rows needed for a vocab (ids need not be contiguous)."""
    return max(vocab.values()) + 1


def _new_model(device: str):
    """Kokoro v0.19 architecture with untrained weights (build_model minus the weight loading).
    Used instead of deepcopy: weight_norm keeps non-leaf tensors that cannot be deep-copied."""
    import json

    from munch import Munch

    from tts.kokoro019.istftnet import Decoder
    from tts.kokoro019.models import ProsodyPredictor, TextEncoder, recursive_munch
    from tts.kokoro019.plbert import load_plbert

    args = recursive_munch(json.loads((Path(__file__).resolve().parent / "kokoro019" / "config.json").read_text()))
    decoder = Decoder(dim_in=args.hidden_dim, style_dim=args.style_dim, dim_out=args.n_mels,
                      resblock_kernel_sizes=args.decoder.resblock_kernel_sizes,
                      upsample_rates=args.decoder.upsample_rates,
                      upsample_initial_channel=args.decoder.upsample_initial_channel,
                      resblock_dilation_sizes=args.decoder.resblock_dilation_sizes,
                      upsample_kernel_sizes=args.decoder.upsample_kernel_sizes,
                      gen_istft_n_fft=args.decoder.gen_istft_n_fft, gen_istft_hop_size=args.decoder.gen_istft_hop_size)
    text_encoder = TextEncoder(channels=args.hidden_dim, kernel_size=5, depth=args.n_layer, n_symbols=args.n_token)
    predictor = ProsodyPredictor(style_dim=args.style_dim, d_hid=args.hidden_dim, nlayers=args.n_layer,
                                 max_dur=args.max_dur, dropout=args.dropout)
    bert = load_plbert()
    bert_encoder = nn.Linear(bert.config.hidden_size, args.hidden_dim)
    return Munch(bert=bert.to(device).eval(), bert_encoder=bert_encoder.to(device).eval(),
                 predictor=predictor.to(device).eval(), decoder=decoder.to(device).eval(),
                 text_encoder=text_encoder.to(device).eval())


def build_from_state(base: Base, state: dict, vocab: dict[str, int]) -> Base:
    """A new Base whose weights are `state`; token tables grow to n_rows(vocab) if needed."""
    model = _new_model(base.device)
    n = n_rows(vocab)
    bert_emb = model["bert"].embeddings.word_embeddings
    if bert_emb.num_embeddings != n:
        model["bert"].embeddings.word_embeddings = nn.Embedding(n, bert_emb.embedding_dim).to(base.device)
    te_emb = model["text_encoder"].embedding
    if te_emb.num_embeddings != n:
        model["text_encoder"].embedding = nn.Embedding(n, te_emb.embedding_dim).to(base.device)
    for p in PARTS:
        sub = {k[len(p) + 1:]: torch.as_tensor(np.asarray(v)) for k, v in state.items() if k.startswith(p + ".")}
        model[p].load_state_dict(sub, strict=True)
        model[p].eval()
    return Base(model=model, vocab=dict(vocab), voice=base.voice, voice_name=base.voice_name,
                device=base.device)


def english_ipa(text: str, lang: str = "a") -> list[str]:
    """v0.19's own English front-end (espeak + its normalisation), one symbol per vocab char.
    lang "a" = American (en-us, used for synthesis), "b" = British (en-gb; v0.19 has British voices)."""
    return list(_kokoro().phonemize(text, lang))


def tokens_from_ipa(base: Base, ipa: list[str]) -> list[int]:
    out = []
    for sym in ipa:
        if sym in base.vocab:
            out.append(base.vocab[sym])
        elif len(sym) > 1 and all(c in base.vocab for c in sym):
            out.extend(base.vocab[c] for c in sym)
        else:
            raise UnknownSymbolError(sym)
    return out


def _mel_fb(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return torch.from_numpy(fb)


def mel_spectrogram(audio: np.ndarray, sr: int = SR, n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> np.ndarray:
    x = torch.as_tensor(audio, dtype=torch.float32)
    spec = torch.stft(x, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True).abs()
    mel = _mel_fb(sr, n_fft, n_mels) @ spec
    return torch.log(torch.clamp(mel, min=1e-5)).numpy()


def forward_core(base: Base, tokens: list[int], speed: float = 1.0):
    """Kokoro v0.19 inference (same maths as kokoro019/kokoro.py forward), also returning durations."""
    m = base.model
    dev = base.device
    ref_s = base.voice[len(tokens)]
    t = torch.LongTensor([[0, *tokens, 0]]).to(dev)
    lengths = torch.LongTensor([t.shape[-1]]).to(dev)
    kok = _kokoro()
    text_mask = kok.length_to_mask(lengths).to(dev)
    bert_dur = m["bert"](t, attention_mask=(~text_mask).int())
    d_en = m["bert_encoder"](bert_dur).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = m["predictor"].text_encoder(d_en, s, lengths, text_mask)
    x, _ = m["predictor"].lstm(d)
    duration = torch.sigmoid(m["predictor"].duration_proj(x)).sum(axis=-1) / speed
    pred_dur = torch.round(duration).clamp(min=1).long()
    aln = torch.zeros(lengths.item(), pred_dur.sum().item(), device=dev)
    c = 0
    for i in range(aln.size(0)):
        aln[i, c:c + pred_dur[0, i].item()] = 1
        c += pred_dur[0, i].item()
    en = d.transpose(-1, -2) @ aln.unsqueeze(0)
    f0, n = m["predictor"].F0Ntrain(en, s)
    t_en = m["text_encoder"](t, lengths, text_mask)
    asr = t_en @ aln.unsqueeze(0)
    audio = m["decoder"](asr, f0, n, ref_s[:, :128]).squeeze()
    return audio, pred_dur[0, 1:-1]


def synth(base: Base, tokens: list[int], speed: float = 1.0) -> SynthOut:
    if len(tokens) > MAX_TOKENS:
        raise ValueError(f"{len(tokens)} tokens exceeds Kokoro's {MAX_TOKENS}-token context")
    if not tokens:
        raise ValueError("no tokens")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    with torch.no_grad():
        audio, dur = forward_core(base, tokens, speed)
    a = audio.float().cpu().numpy().astype(np.float32)
    return SynthOut(audio=a, durations=dur.cpu().numpy(), mel=mel_spectrogram(a))
