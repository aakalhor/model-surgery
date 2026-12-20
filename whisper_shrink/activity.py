"""Activity statistics of the UNMODIFIED model on a set of clips (harness side; the editor gets the saved npz).

Keys ("{part}.{i}" uses ORIGINAL layer indices):
  {part}.{i}.ffn.mean_act   mean post-GELU activation over ALL positions the model sees (incl. padded audio
                            frames) -> the compensation formula's input
  {part}.{i}.ffn.mean_abs   mean |activation| over real-audio frames (encoder) / all tokens (decoder)
  {part}.{i}.ffn.fire_rate  fraction of those positions with activation > 0
  {enc.i.self|dec.i.self|dec.i.cross}.head.out_norm   mean L2 norm of each head's contribution via out_proj
  {...}.head.entropy        mean attention entropy (nats) of each head
  tokens.count              ids the full model emits on these clips
Decoder statistics are taken while teacher-forcing the full model's own greedy transcript.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from whisper_shrink import decode, load
from whisper_shrink.data import load_audio, split_hash

OUT = Path(__file__).resolve().parent / "out" / "activity"
SAMPLES_PER_FRAME = 320  # 16 kHz audio -> 50 encoder frames per second


def compensation(state: dict, stats: dict, layer_key: str, removed: list[int]) -> np.ndarray:
    """bias_add for "{layer_key}.fc2" when `removed` (original unit indices) are cut from an UNCUT state:
    fc2.weight[:, removed] @ mean_act[removed]."""
    part, i = layer_key.split(".")
    w = state[f"model.{part}.layers.{i}.fc2.weight"].float().cpu().numpy()
    m = np.asarray(stats[f"{layer_key}.ffn.mean_act"], dtype=np.float64)
    r = np.asarray(sorted(removed), dtype=np.int64)
    return (w[:, r].astype(np.float64) @ m[r]).astype(np.float32)


FORMULAS = {"ffn_mean": compensation}


class _Acc:
    def __init__(self):
        self.s = defaultdict(lambda: 0.0)
        self.n = defaultdict(lambda: 0)

    def add(self, k, v, n):
        self.s[k] = self.s[k] + v
        self.n[k] += n

    def result(self):
        return {k: (np.asarray(self.s[k].cpu() if torch.is_tensor(self.s[k]) else self.s[k], dtype=np.float64)
                    / max(1, self.n[k])).astype(np.float32) for k in self.s}


def _hooks(model, acc: _Acc, valid: dict):
    hs = []
    parts = [("encoder", model.model.encoder.layers, "self_attn", "self"),
             ("decoder", model.model.decoder.layers, "self_attn", "self"),
             ("decoder", model.model.decoder.layers, "encoder_attn", "cross")]
    for part, layers, _, _ in parts[:2]:
        for i, lay in enumerate(layers):
            def ffn(mod, args, part=part, i=i):
                x = args[0][0].float()  # (T, W)
                acc.add(f"{part}.{i}.ffn.mean_act", x.sum(0), x.shape[0])
                xv = x[: valid[part]]
                acc.add(f"{part}.{i}.ffn.mean_abs", xv.abs().sum(0), xv.shape[0])
                acc.add(f"{part}.{i}.ffn.fire_rate", (xv > 0).float().sum(0), xv.shape[0])
            hs.append(lay.fc2.register_forward_pre_hook(ffn))
    for part, layers, name, kind in parts:
        for i, lay in enumerate(layers):
            attn = getattr(lay, name)
            H = attn.num_heads

            def outn(mod, args, part=part, i=i, kind=kind, H=H):
                x = args[0][0].float()[: valid[part]]  # (T, H*64)
                w = mod.weight.float()  # (1280, H*64)
                norms = torch.stack([(x[:, h * 64:(h + 1) * 64] @ w[:, h * 64:(h + 1) * 64].T).norm(dim=-1).mean()
                                     for h in range(H)])
                acc.add(f"{part}.{i}.{kind}.head.out_norm", norms, 1)
            hs.append(attn.out_proj.register_forward_pre_hook(outn))

            def ent(mod, args, kwargs, out, part=part, i=i, kind=kind, H=H):
                h = (args[0] if args else kwargs["hidden_states"])[0].float()
                kv = kwargs.get("key_value_states")
                kv = h if kv is None else kv[0].float()
                q = (h @ mod.q_proj.weight.float().T + mod.q_proj.bias.float()) * mod.scaling
                k = kv @ mod.k_proj.weight.float().T
                q = q.view(q.shape[0], H, 64).transpose(0, 1)
                k = k.view(k.shape[0], H, 64).transpose(0, 1)
                sc = q @ k.transpose(1, 2)
                if part == "decoder" and kind == "self":
                    t = sc.shape[-1]
                    sc = sc.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool, device=sc.device), 1), -1e9)
                p = sc.softmax(-1)
                e = -(p * (p + 1e-12).log()).sum(-1)[:, : valid[part]].mean(-1)
                acc.add(f"{part}.{i}.{kind}.head.entropy", e, 1)
            hs.append(attn.register_forward_hook(ent, with_kwargs=True))
    return hs


@torch.no_grad()
def collect(items, cache_name: str, sw=None, cache_dir=None) -> dict[str, np.ndarray]:
    f = Path(cache_dir or OUT) / f"{cache_name}_{split_hash(items)}.npz"
    if f.exists():
        return dict(np.load(f))
    own = sw is None
    if own:
        sw = load.load_shrunk(*load.load_full())
    acc, valid = _Acc(), {}
    tokens = np.zeros(51866, dtype=np.int64)
    m = sw.model
    for it in items:
        a = load_audio(it)
        feats = decode.features([a])
        ids = decode.greedy_ids(sw, feats)[0]
        for t in ids:
            tokens[t] += 1
        seq = torch.tensor([decode.prompt_ids() + ids + [decode.EOT]], device=feats.device)
        valid["encoder"] = min(1500, math.ceil(len(a) / SAMPLES_PER_FRAME))
        valid["decoder"] = seq.shape[1]
        hs = _hooks(m, acc, valid)
        try:
            enc = m.model.encoder(feats).last_hidden_state
            m.model.decoder(input_ids=seq, encoder_hidden_states=enc, use_cache=False)
        finally:
            for h in hs:
                h.remove()
    out = acc.result()
    out["tokens.count"] = tokens
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out
