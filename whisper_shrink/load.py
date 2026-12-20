"""Load Whisper large-v3 as a state dict, cut it structurally, and rebuild a (ragged) model from the cut state.

Layout (config["layout"]) records what is left, in ORIGINAL indices:
  encoder: [{"orig": i, "heads": [h...], "ffn": [unit...]}]
  decoder: [{"orig": i, "self_heads": [...], "cross_heads": [...], "ffn": [...]}]
  vocab:   None (all) or [token id...]
Cuts (apply_cuts) also use original indices; see the plan's Task 3 for the schema.
"""
from __future__ import annotations

import copy
import json

import torch
from torch import nn

from whisper_shrink.fetch import ROOT

MODEL_DIR = ROOT / "whisper-large-v3"
HD = 64  # head dim
TIED = "proj_out.weight"


def load_full(device: str = "cuda") -> tuple[dict[str, torch.Tensor], dict]:
    from safetensors.torch import load_file

    state = load_file(str(MODEL_DIR / "model.safetensors"), device=device)
    state.pop(TIED, None)
    state = {k: v.half() for k, v in state.items()}
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    H = cfg["encoder_attention_heads"]
    cfg["layout"] = {
        "encoder": [{"orig": i, "heads": list(range(H)), "ffn": list(range(cfg["encoder_ffn_dim"]))}
                    for i in range(cfg["encoder_layers"])],
        "decoder": [{"orig": i, "self_heads": list(range(H)), "cross_heads": list(range(H)),
                     "ffn": list(range(cfg["decoder_ffn_dim"]))} for i in range(cfg["decoder_layers"])],
        "vocab": None,
    }
    return state, cfg


def count_params(state: dict) -> int:
    return sum(v.numel() for k, v in state.items() if k != TIED)


def _pos(layout: dict, part: str, orig: int) -> int:
    for p, e in enumerate(layout[part]):
        if e["orig"] == orig:
            return p
    raise KeyError(f"{part} layer {orig} is not present (already dropped?)")


def _sel(cur: list[int], kept: list[int], what: str) -> list[int]:
    where = {v: i for i, v in enumerate(cur)}
    missing = [k for k in kept if k not in where]
    if missing:
        raise KeyError(f"{what}: {missing[:5]} not present")
    return [where[k] for k in kept]


def _rows(idx: list[int], device) -> torch.Tensor:
    return torch.tensor([h * HD + j for h in idx for j in range(HD)], dtype=torch.long, device=device)


def apply_cuts(state: dict, config: dict, cuts: dict) -> tuple[dict, dict]:
    """Return a NEW (state, config) with the cuts applied. Inputs are never modified."""
    st, cfg = dict(state), copy.deepcopy(config)
    L = cfg["layout"]
    for key, kept in (cuts.get("heads") or {}).items():
        part, i, kind = key.split(".")
        p = _pos(L, part, int(i))
        field = "heads" if part == "encoder" else f"{kind}_heads"
        idx = _sel(L[part][p][field], sorted(kept), key)
        mod = "self_attn" if kind == "self" else "encoder_attn"
        pre = f"model.{part}.layers.{p}.{mod}"
        r = _rows(idx, st[f"{pre}.q_proj.weight"].device)
        for n in ("q_proj", "k_proj", "v_proj"):
            st[f"{pre}.{n}.weight"] = st[f"{pre}.{n}.weight"].index_select(0, r)
            if f"{pre}.{n}.bias" in st:
                st[f"{pre}.{n}.bias"] = st[f"{pre}.{n}.bias"].index_select(0, r)
        st[f"{pre}.out_proj.weight"] = st[f"{pre}.out_proj.weight"].index_select(1, r)
        L[part][p][field] = sorted(kept)
    for key, kept in (cuts.get("ffn") or {}).items():
        part, i = key.split(".")
        p = _pos(L, part, int(i))
        idx = _sel(L[part][p]["ffn"], sorted(kept), key)
        pre = f"model.{part}.layers.{p}"
        r = torch.tensor(idx, dtype=torch.long, device=st[f"{pre}.fc1.weight"].device)
        st[f"{pre}.fc1.weight"] = st[f"{pre}.fc1.weight"].index_select(0, r)
        st[f"{pre}.fc1.bias"] = st[f"{pre}.fc1.bias"].index_select(0, r)
        st[f"{pre}.fc2.weight"] = st[f"{pre}.fc2.weight"].index_select(1, r)
        L[part][p]["ffn"] = sorted(kept)
    for key, vec in (cuts.get("bias_add") or {}).items():
        # "encoder.{i}.fc2" | "decoder.{i}.fc2" | "{part}.{i}.self.out" | "decoder.{i}.cross.out"
        bits = key.split(".")
        part, i = bits[0], int(bits[1])
        p = _pos(L, part, i)
        if bits[2] == "fc2":
            k = f"model.{part}.layers.{p}.fc2.bias"
        else:
            k = f"model.{part}.layers.{p}.{'self_attn' if bits[2] == 'self' else 'encoder_attn'}.out_proj.bias"
        st[k] = st[k] + torch.tensor(vec, dtype=st[k].dtype, device=st[k].device)
    for part, drop in (cuts.get("drop_layers") or {}).items():
        drop_pos = {_pos(L, part, int(o)) for o in drop}
        keep_pos = [p for p in range(len(L[part])) if p not in drop_pos]
        new_pos = {old: new for new, old in enumerate(keep_pos)}
        pre = f"model.{part}.layers."
        out = {}
        for k, v in st.items():
            if k.startswith(pre):
                old = int(k[len(pre):].split(".", 1)[0])
                if old in new_pos:
                    out[f"{pre}{new_pos[old]}.{k[len(pre):].split('.', 1)[1]}"] = v
            else:
                out[k] = v
        st = out
        L[part] = [L[part][p] for p in keep_pos]
    if cuts.get("vocab") is not None:
        kept = sorted(set(int(t) for t in cuts["vocab"]))
        cur = L["vocab"] if L["vocab"] is not None else list(range(st["model.decoder.embed_tokens.weight"].shape[0]))
        idx = _sel(cur, kept, "vocab")
        w = st["model.decoder.embed_tokens.weight"]
        st["model.decoder.embed_tokens.weight"] = w.index_select(0, torch.tensor(idx, device=w.device))
        L["vocab"] = kept
    return st, cfg


class ZeroAttn(nn.Module):
    """An attention block with every head removed: its output is out_proj's bias. Self-attention still
    pushes empty (0-head) keys/values into the cache so cache lengths and causal masks stay right."""

    def __init__(self, d: int, is_cross: bool, layer_idx: int | None):
        super().__init__()
        self.q_proj = nn.Linear(d, 0)
        self.k_proj = nn.Linear(d, 0, bias=False)
        self.v_proj = nn.Linear(d, 0)
        self.out_proj = nn.Linear(0, d)
        self.is_cross, self.layer_idx = is_cross, layer_idx

    def forward(self, hidden_states, key_value_states=None, past_key_values=None, attention_mask=None,
                output_attentions=False, **kw):
        from transformers.cache_utils import EncoderDecoderCache

        b, t = hidden_states.shape[:2]
        if not self.is_cross and isinstance(past_key_values, EncoderDecoderCache):
            e = hidden_states.new_zeros(b, 0, t, HD)
            past_key_values.self_attention_cache.update(e, e, self.layer_idx)
        out = self.out_proj.bias.to(hidden_states.dtype).expand(b, t, -1)
        return out, None


def _resize_attn(layer, name: str, n: int, is_cross: bool, layer_idx):
    attn = getattr(layer, name)
    d = attn.out_proj.out_features
    if n == 0:
        setattr(layer, name, ZeroAttn(d, is_cross, layer_idx))
        return
    attn.q_proj = nn.Linear(d, n * HD)
    attn.k_proj = nn.Linear(d, n * HD, bias=False)
    attn.v_proj = nn.Linear(d, n * HD)
    attn.out_proj = nn.Linear(n * HD, d)
    attn.num_heads = n


def _resize_ffn(layer, n: int):
    d = layer.fc1.in_features
    layer.fc1 = nn.Linear(d, n)
    layer.fc2 = nn.Linear(n, d)


class ShrunkWhisper:
    def __init__(self, model, vocab: list[int] | None, device, model_dir=MODEL_DIR):
        self.model, self.device, self.model_dir = model, device, model_dir
        self.vocab = None if vocab is None else torch.tensor(vocab, dtype=torch.long, device=device)
        self.inv = None if vocab is None else {t: i for i, t in enumerate(vocab)}

    def to_pos(self, ids):
        if self.inv is None:
            return ids
        return [[self.inv[t] for t in row] for row in ids] if isinstance(ids, list) else \
            torch.tensor([[self.inv[int(t)] for t in row] for row in ids.tolist()], device=self.device)

    def to_orig(self, pos: torch.Tensor) -> torch.Tensor:
        return pos if self.vocab is None else self.vocab[pos]

    @torch.no_grad()
    def logits(self, ids_orig: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        ids = self.to_pos(ids_orig)
        h = self.model.model.decoder(input_ids=ids, encoder_hidden_states=enc, use_cache=False).last_hidden_state
        return self.model.proj_out(h)


def _hf_config(cfg: dict, n_enc: int, n_dec: int, vocab: list[int] | None):
    from transformers import WhisperConfig

    # num_hidden_layers is an alias of encoder_layers in WhisperConfig and would override the real count
    c = {k: v for k, v in cfg.items() if k not in ("layout", "num_hidden_layers")}
    c["encoder_layers"], c["decoder_layers"] = n_enc, n_dec
    if vocab is not None:
        c["vocab_size"] = len(vocab)
        c["pad_token_id"] = None
    conf = WhisperConfig(**c)
    conf._attn_implementation = "sdpa"
    return conf


def _assign(m, state: dict, device):
    missing, unexpected = m.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if k != TIED]
    if missing or unexpected:
        raise RuntimeError(f"state/model mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    m.proj_out.weight = m.model.decoder.embed_tokens.weight
    return m.to(device).eval()


def load_shrunk(state: dict, config: dict, device: str = "cuda") -> ShrunkWhisper:
    from transformers import WhisperForConditionalGeneration

    L = config["layout"]
    conf = _hf_config(config, len(L["encoder"]), len(L["decoder"]), L["vocab"])
    with torch.device("meta"):
        m = WhisperForConditionalGeneration(conf)
        for i, e in enumerate(L["encoder"]):
            lay = m.model.encoder.layers[i]
            _resize_attn(lay, "self_attn", len(e["heads"]), False, None)
            _resize_ffn(lay, len(e["ffn"]))
        for i, e in enumerate(L["decoder"]):
            lay = m.model.decoder.layers[i]
            _resize_attn(lay, "self_attn", len(e["self_heads"]), False, i)
            _resize_attn(lay, "encoder_attn", len(e["cross_heads"]), True, i)
            _resize_ffn(lay, len(e["ffn"]))
    return ShrunkWhisper(_assign(m, state, device), L["vocab"], device)


def stock_model(state: dict, config: dict, device: str = "cuda"):
    """The unmodified Hugging Face class on the same (uncut) tensors, for equivalence tests."""
    from transformers import WhisperForConditionalGeneration

    L = config["layout"]
    with torch.device("meta"):
        m = WhisperForConditionalGeneration(_hf_config(config, len(L["encoder"]), len(L["decoder"]), None))
    return _assign(m, state, device)
