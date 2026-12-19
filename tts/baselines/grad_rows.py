"""Baseline 3 (no LLM, equal data): start from the closed-form system and fit ONLY the token rows it
wrote (x, ɢ, r in both tables) by gradient, with the CTC loss of the frozen light Persian ASR on the
synthesized audio of the same 5 dev clips Fable sees. No audio-to-audio or timbre loss: the target is
the transcript, so nothing pulls the voice toward the ManaTTS speaker. Everything else is frozen.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tts.data_mana import split_items
from tts.eval.asr import _ctc, _norm_fa, release_models
from tts.inventory import editor_english_sentences
from tts.kokoro_io import Base, build_from_state, english_ipa, forward_core, tokens_from_ipa
from tts.system import System

_KERNEL = None


def _resample_kernel(device):
    """Windowed-sinc low-pass for 24 kHz -> 16 kHz (up 2, filter at 48 kHz, down 3)."""
    global _KERNEL
    if _KERNEL is None or _KERNEL.device != torch.device(device):
        from scipy.signal import firwin

        _KERNEL = torch.tensor(firwin(97, 8000, fs=48000) * 2, dtype=torch.float32, device=device)
    return _KERNEL


def to16k_torch(x: torch.Tensor) -> torch.Tensor:
    k = _resample_kernel(x.device)
    up = torch.zeros(x.shape[-1] * 2, device=x.device, dtype=x.dtype)
    up[::2] = x
    y = F.conv1d(up[None, None], k[None, None], padding=len(k) // 2)[0, 0]
    return y[::3]


def diff_synth(base: Base, tokens: list[int]) -> torch.Tensor:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    with torch.backends.cudnn.flags(enabled=False):  # cuDNN RNN backward needs train mode
        audio, _ = forward_core(base, tokens)
    return audio


def _targets(proc, text: str, kind: str) -> list[int]:
    t = _norm_fa(text) if kind == "ctc" else text.upper()
    if kind == "en":
        t = "".join(c for c in t if c.isalpha() or c in " '")
    ids = proc.tokenizer(t).input_ids
    unk = proc.tokenizer.unk_token_id
    return [i for i in ids if i != unk]


def ctc_items(base_or_sys, kind: str = "ctc") -> list[tuple[list[int], str]]:
    """(token ids, transcript) for the 5 dev clips, through the closed-form system's phoneme map."""
    from tts.baselines.closed_form import closed_form_system

    sysm = base_or_sys if isinstance(base_or_sys, System) else closed_form_system(base_or_sys)
    return [(sysm.phoneme_map(it["ipa"]), it["text"]) for it in split_items("dev")]


def english_items(base: Base) -> list[tuple[list[int], str]]:
    return [(tokens_from_ipa(base, english_ipa(s)), s) for s in editor_english_sentences()[:5]]


def _loss(base, proc, model, tokens, text, kind):
    audio = diff_synth(base, tokens)
    x = to16k_torch(audio)
    x = (x - x.mean()) / torch.sqrt(x.var() + 1e-7)
    logp = model(x[None]).logits.log_softmax(-1)[0]  # T x V
    tgt = torch.tensor(_targets(proc, text, kind), device=logp.device)
    return F.ctc_loss(logp[:, None], tgt[None], torch.tensor([logp.shape[0]]), torch.tensor([len(tgt)]),
                      blank=proc.tokenizer.pad_token_id, zero_infinity=True)


def fit_rows(base: Base, items, rows: list[int], kind: str = "ctc", steps: int = 300, lr: float = 1e-2,
             seed: int = 0):
    """Fit only `rows` of both token tables. Returns (numpy state, per-step mean loss)."""
    torch.manual_seed(seed)
    proc, model = _ctc(kind)
    for p in model.parameters():
        p.requires_grad_(False)
    m = base.model
    for part in m.values():
        for p in part.parameters():
            p.requires_grad_(False)
    tables = [m["bert"].embeddings.word_embeddings.weight, m["text_encoder"].embedding.weight]
    keep = [t.detach().clone() for t in tables]
    for t in tables:
        t.requires_grad_(True)
    opt = torch.optim.Adam(tables, lr=lr)
    idx = torch.tensor(rows, device=tables[0].device)
    hist = []
    try:
        for _ in range(steps + 1):
            opt.zero_grad()
            total = 0.0
            for toks, text in items:
                loss = _loss(base, proc, model, toks, text, kind) / len(items)
                loss.backward()
                total += float(loss.detach())
            hist.append(total)
            if len(hist) == steps + 1:
                break
            for t in tables:  # only the chosen rows may move
                mask = torch.ones(t.shape[0], dtype=torch.bool, device=t.device)
                mask[idx] = False
                t.grad[mask] = 0
            opt.step()
            with torch.no_grad():
                for t, k in zip(tables, keep):
                    mask = torch.ones(t.shape[0], dtype=torch.bool, device=t.device)
                    mask[idx] = False
                    t[mask] = k[mask]
    finally:
        for t in tables:
            t.requires_grad_(False)
    state = base.model_state()
    for name, t, k in zip(base.table_names, tables, keep):
        with torch.no_grad():
            t.copy_(k)  # leave the passed-in base untouched
    out = {kk: v for kk, v in state.items()}
    return out, hist


def grad_rows_system(base: Base, steps: int = 300, lr: float = 1e-2, seed: int = 0) -> tuple[System, list[float]]:
    from tts.baselines.closed_form import TARGETS, closed_form_system

    cf = closed_form_system(base)
    rows = [cf.base.vocab[s] for s in TARGETS]
    state, hist = fit_rows(cf.base, ctc_items(cf, "ctc"), rows, "ctc", steps, lr, seed)
    release_models()
    new = build_from_state(cf.base, state, cf.base.vocab)
    return System("grad_rows", new, _rebind(cf, new)), hist


def _rebind(cf: System, new_base: Base):
    from tts.baselines.closed_form import TARGETS
    from tts.baselines.common import make_map

    return make_map(new_base, {"g": "ɡ"}, {s: new_base.vocab[s] for s in TARGETS})
