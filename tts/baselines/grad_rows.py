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
    logp = logp.float().cpu()  # CUDA ctc_loss backward is non-deterministic; the CPU one is not
    tgt = torch.tensor(_targets(proc, text, kind))
    return F.ctc_loss(logp[:, None], tgt[None], torch.tensor([logp.shape[0]]), torch.tensor([len(tgt)]),
                      blank=proc.tokenizer.pad_token_id, zero_infinity=True)


def fit_rows(base: Base, items, rows: list[int], kind: str = "ctc", steps: int = 300, lr: float = 1e-2,
             seed: int = 0, ckpt=None, chunk: int | None = None, keep_best: bool = False):
    """Fit only `rows` of both token tables. Returns (numpy state, per-step loss history).
    With `ckpt` (a path) and `chunk`, runs at most `chunk` optimizer steps per call and resumes from the
    checkpoint; the run is finished when len(history) == steps + 1. With keep_best, the returned state holds
    the rows at the lowest loss seen (history[i] is the loss after i steps)."""
    torch.manual_seed(seed)
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)  # the vocoder's reflection-pad backward has no deterministic CUDA kernel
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
    from pathlib import Path as _P
    if ckpt is not None and _P(ckpt).exists():
        ck = torch.load(ckpt, map_location=tables[0].device, weights_only=True)
        with torch.no_grad():
            for t, saved in zip(tables, ck["tables"]):
                t.copy_(saved)
        opt.load_state_dict(ck["opt"])
        hist = list(ck["hist"])
        best_tabs = ck.get("best")
    if not (ckpt is not None and _P(ckpt).exists()):
        best_tabs = None
    best_loss = min(hist) if hist else float("inf")
    budget = chunk if chunk is not None else steps + 1
    done_steps = 0
    try:
        while len(hist) < steps + 1:
            opt.zero_grad()
            total = 0.0
            for toks, text in items:
                loss = _loss(base, proc, model, toks, text, kind) / len(items)
                loss.backward()
                total += float(loss.detach())
            hist.append(total)
            if total < best_loss:
                best_loss = total
                best_tabs = [t.detach().clone() for t in tables]
            if len(hist) == steps + 1:
                break
            if done_steps >= budget:
                hist.pop()  # this loss is recomputed after resuming, before the next step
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
            done_steps += 1
    finally:
        torch.use_deterministic_algorithms(prev_det)
        if ckpt is not None:
            torch.save({"tables": [t.detach().clone() for t in tables], "opt": opt.state_dict(), "hist": hist,
                        "best": best_tabs}, ckpt)
        for t in tables:
            t.requires_grad_(False)
    if keep_best and best_tabs is not None:
        with torch.no_grad():
            for t, b in zip(tables, best_tabs):
                t.copy_(b)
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

    from tts.baselines.naive import naive_map
    return naive_map(new_base, {s: new_base.vocab[s] for s in TARGETS})
