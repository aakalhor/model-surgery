"""Workspace-local Kokoro v0.19 loader and synthesizer (reads ../weights and ../kokoro019)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PARTS = ("bert", "bert_encoder", "predictor", "decoder", "text_encoder")


def _espeak():
    import espeakng_loader
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())


def load_state():
    with np.load(WS / "weights" / "state.npz") as z:
        state = {k: z[k] for k in z.files}
    vocab = json.loads((WS / "weights" / "vocab.json").read_text(encoding="utf-8"))
    return state, vocab


def n_rows(vocab):
    return max(vocab.values()) + 1


def build(state, vocab):
    from munch import Munch

    from kokoro019.istftnet import Decoder
    from kokoro019.models import ProsodyPredictor, TextEncoder, recursive_munch
    from kokoro019.plbert import load_plbert

    a = recursive_munch(json.loads((WS / "kokoro019" / "config.json").read_text()))
    dec = Decoder(dim_in=a.hidden_dim, style_dim=a.style_dim, dim_out=a.n_mels,
                  resblock_kernel_sizes=a.decoder.resblock_kernel_sizes, upsample_rates=a.decoder.upsample_rates,
                  upsample_initial_channel=a.decoder.upsample_initial_channel,
                  resblock_dilation_sizes=a.decoder.resblock_dilation_sizes,
                  upsample_kernel_sizes=a.decoder.upsample_kernel_sizes,
                  gen_istft_n_fft=a.decoder.gen_istft_n_fft, gen_istft_hop_size=a.decoder.gen_istft_hop_size)
    te = TextEncoder(channels=a.hidden_dim, kernel_size=5, depth=a.n_layer, n_symbols=n_rows(vocab))
    pr = ProsodyPredictor(style_dim=a.style_dim, d_hid=a.hidden_dim, nlayers=a.n_layer, max_dur=a.max_dur,
                          dropout=a.dropout)
    bert = load_plbert()
    bert.embeddings.word_embeddings = nn.Embedding(n_rows(vocab), bert.config.embedding_size)
    m = Munch(bert=bert, bert_encoder=nn.Linear(bert.config.hidden_size, a.hidden_dim), predictor=pr,
              decoder=dec, text_encoder=te)
    for p in PARTS:
        sub = {k[len(p) + 1:]: torch.as_tensor(np.asarray(v)) for k, v in state.items() if k.startswith(p + ".")}
        m[p].load_state_dict(sub, strict=True)
        m[p].to(DEV).eval()
    voice = torch.as_tensor(np.load(WS / "weights" / "voice.npy")).to(DEV)
    return m, voice


def synth(m, voice, tokens):
    if not tokens or len(tokens) > 510:
        raise ValueError(f"{len(tokens)} tokens: need 1..510")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    _espeak()
    from kokoro019.kokoro import length_to_mask

    with torch.no_grad():
        ref = voice[len(tokens)]
        t = torch.LongTensor([[0, *tokens, 0]]).to(DEV)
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
    return audio.float().cpu().numpy(), dur[0, 1:-1].cpu().numpy()


def english_ipa(text):
    _espeak()
    from kokoro019 import kokoro

    return kokoro.phonemize(text, "a")


def load_edit(path):
    spec = importlib.util.spec_from_file_location("user_edit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.edit
