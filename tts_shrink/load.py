"""[venv_vox] Structural cuts of the fixed-voice VoXtream3 and their installation into a generator.

State: the fixed-voice system's persistent tensors. Generator keys are as in `g.model.state_dict()`,
Mimi keys are prefixed "mimi.". Layer keys use current positions; `config["layout"]` maps positions
to original indices. Cuts name original indices only (see `apply_cuts`).
"""
from __future__ import annotations

import copy
import re
import types

import torch
import torch.nn.functional as F
from torch import nn

TRANSFORMERS = ("phone_former", "temp_former", "dep_former")
MIMI_TR = "mimi.decoder_transformer.transformer.layers"


# ---------------------------------------------------------------- state and layout

def _q_per_kv(attn) -> int:
    return attn.num_heads // attn.num_kv_heads


def load_full_state(g) -> tuple[dict, dict]:
    """The fixed-voice state (CPU) and its layout, from an unmodified stripped generator."""
    if getattr(g, "_installed", False):
        raise RuntimeError("load_full_state needs a generator no cut was installed into")
    state = {k: v.detach().cpu().clone() for k, v in g.model.state_dict().items()}
    state.update({f"mimi.{k}": v.detach().cpu().clone() for k, v in g.mimi.state_dict().items()})
    m = g.model
    layout = {"q_per_kv": {}, "head_dim": {}}
    for p in TRANSFORMERS:
        layers = getattr(m, p).layers
        a = layers[0].attn
        layout["q_per_kv"][p] = _q_per_kv(a)
        layout["head_dim"][p] = a.head_dim
        layout[p] = [{"orig": i, "kv": list(range(l.attn.num_kv_heads)), "q": list(range(l.attn.num_heads)),
                      "mlp": list(range(l.mlp.w1.out_features))} for i, l in enumerate(layers)]
    mt = g.mimi.decoder_transformer.transformer.layers
    layout["head_dim"]["mimi_tr"] = mt[0].self_attn.embed_dim // mt[0].self_attn.num_heads
    layout["mimi_tr"] = [{"orig": i, "heads": list(range(l.self_attn.num_heads)),
                          "mlp": list(range(l.linear1.out_features))} for i, l in enumerate(mt)]
    h = m.mog_head
    trunk = [l for l in h.mlp if hasattr(l, "gate_proj")]
    layout["mog"] = {"trunk": [{"orig": i, "mlp": list(range(l.gate_proj.out_features))} for i, l in enumerate(trunk)],
                     "components": list(range(h.num_components)), "rank": list(range(h.low_rank))}
    layout["phone_rows"] = list(range(m.phone_embeddings.weight.shape[0]))
    layout["lang_rows"] = list(range(m.lang_embeddings.weight.shape[0]))
    return state, {"layout": layout}


def save_fixed_state(state: dict, config: dict, path, layout_path) -> None:
    """Write the fixed-voice state (safetensors) and its layout (json) for editors and the scorer."""
    import json
    from pathlib import Path

    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))
    Path(layout_path).write_text(json.dumps(config), encoding="utf-8")


def load_fixed_state(path, layout_path, device: str = "cpu") -> tuple[dict, dict]:
    import json
    from pathlib import Path

    from safetensors.torch import load_file
    return load_file(str(path), device=device), json.loads(Path(layout_path).read_text(encoding="utf-8"))


def count_params(state: dict) -> int:
    return sum(t.numel() for t in state.values() if t.is_floating_point() or t.numel() > 1)


# ---------------------------------------------------------------- cuts

def _pos(entries: list[dict], orig: int, what: str) -> int:
    for i, e in enumerate(entries):
        if e["orig"] == orig:
            return i
    raise KeyError(f"{what}: layer {orig} is not in the model (already dropped?)")


def _sel(cur: list[int], kept: list[int], what: str) -> list[int]:
    bad = [k for k in kept if k not in cur]
    if bad:
        raise ValueError(f"{what}: indices {bad[:5]} are not present")
    return [cur.index(k) for k in sorted(set(kept), key=kept.index)]


def _rows(t: torch.Tensor, idx: list[int], dim: int = 0) -> torch.Tensor:
    return t.index_select(dim, torch.tensor(idx, dtype=torch.long)).contiguous()


def _block_idx(pos: list[int], size: int) -> list[int]:
    return [p * size + j for p in pos for j in range(size)]


def _renumber(state: dict, prefix: str, mapping: dict[int, int]) -> dict:
    pat = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.(.*)$")
    out = {}
    for k, v in state.items():
        mt = pat.match(k)
        if not mt:
            out[k] = v
            continue
        i = int(mt.group(1))
        if i in mapping:
            out[f"{prefix}.{mapping[i]}.{mt.group(2)}"] = v
    return out


def _part_of(key: str) -> tuple[str, int]:
    part, i = key.rsplit(".", 1)
    return part, int(i)


def apply_cuts(state: dict, config: dict, cuts: dict) -> tuple[dict, dict]:
    """Apply `cuts` (original indices; missing keys keep all):
    {"drop_layers": {"phone_former"|"temp_former"|"dep_former"|"mimi_tr"|"mog.trunk": [orig…]},
     "kv": {"<tr>.<i>": [kept kv groups]}, "q": {"<tr>.<i>": [kept query heads]},
     "heads": {"mimi_tr.<i>": [kept heads]},
     "mlp": {"<tr>.<i>" | "mimi_tr.<i>" | "mog.trunk.<i>": [kept units]},
     "mog_components": [...], "mog_rank": [...], "phone_rows": [...], "lang_rows": [...],
     "bias_add": {"<tr>.<i>" | "mimi_tr.<i>" | "mog.trunk.<i>": [float × out_dim]}}"""
    s = dict(state)
    lay = copy.deepcopy(config["layout"])

    # heads, groups and units (before drops, so a cut and a drop of the same layer both work)
    for key, kv_kept in (cuts.get("kv") or {}).items():
        p, o = _part_of(key)
        e = lay[p][_pos(lay[p], o, key)]
        q_kept = (cuts.get("q") or {}).get(key, [h for h in e["q"] if h // lay["q_per_kv"][p] in kv_kept])
        _cut_attn(s, lay, p, o, kv_kept, q_kept)
    for key, q_kept in (cuts.get("q") or {}).items():
        if key in (cuts.get("kv") or {}):
            continue
        p, o = _part_of(key)
        e = lay[p][_pos(lay[p], o, key)]
        _cut_attn(s, lay, p, o, e["kv"], q_kept)
    for key, kept in (cuts.get("heads") or {}).items():
        _, o = _part_of(key)
        e = lay["mimi_tr"][_pos(lay["mimi_tr"], o, key)]
        pos = _sel(e["heads"], kept, key)
        hd = lay["head_dim"]["mimi_tr"]
        n = len(e["heads"]) * hd
        pre = f"{MIMI_TR}.{_pos(lay['mimi_tr'], o, key)}.self_attn"
        w = s[f"{pre}.in_projs.0.weight"]
        rows = [t * n + r for t in range(3) for r in _block_idx(pos, hd)]
        s[f"{pre}.in_projs.0.weight"] = _rows(w, rows)
        s[f"{pre}.out_projs.0.weight"] = _rows(s[f"{pre}.out_projs.0.weight"], _block_idx(pos, hd), 1)
        e["heads"] = [e["heads"][i] for i in pos]
    for key, kept in (cuts.get("mlp") or {}).items():
        _cut_mlp(s, lay, key, kept)

    # palette components and rank
    mog = lay["mog"]
    comp_pos = _sel(mog["components"], cuts["mog_components"], "mog_components") if "mog_components" in cuts \
        else list(range(len(mog["components"])))
    rank_pos = _sel(mog["rank"], cuts["mog_rank"], "mog_rank") if "mog_rank" in cuts else list(range(len(mog["rank"])))
    if "mog_components" in cuts or "mog_rank" in cuts:
        R = len(mog["rank"])
        s["mog_head.proj_logits.weight"] = _rows(s["mog_head.proj_logits.weight"], comp_pos)
        s["mog_head.proj_mus.weight"] = _rows(s["mog_head.proj_mus.weight"], [c * R + r for c in comp_pos for r in rank_pos])
        lm = s["mog_head.low_mat"]
        s["mog_head.low_mat"] = _rows(_rows(lm, comp_pos, 0), rank_pos, 2)
        mog["components"] = [mog["components"][i] for i in comp_pos]
        mog["rank"] = [mog["rank"][i] for i in rank_pos]

    # embedding rows
    for name, key in (("phone_rows", "phone_embeddings.weight"), ("lang_rows", "lang_embeddings.weight")):
        if name in cuts:
            pos = _sel(lay[name], cuts[name], name)
            s[key] = _rows(s[key], pos)
            lay[name] = [lay[name][i] for i in pos]

    # compensation biases on the down projection of an MLP
    for key, vec in (cuts.get("bias_add") or {}).items():
        bk = _down_key(lay, key) + ".bias"
        v = torch.tensor(vec, dtype=s[_down_key(lay, key) + ".weight"].dtype)
        s[bk] = s[bk] + v if bk in s else v

    # whole layers last
    for part, drops in (cuts.get("drop_layers") or {}).items():
        if part == "mog.trunk":
            entries, prefix = mog["trunk"], "mog_head.mlp"
        elif part == "mimi_tr":
            entries, prefix = lay["mimi_tr"], MIMI_TR
        else:
            entries, prefix = lay[part], f"{part}.layers"
        keep = [i for i, e in enumerate(entries) if e["orig"] not in set(drops)]
        missing = set(drops) - {e["orig"] for e in entries}
        if missing:
            raise KeyError(f"drop_layers {part}: {sorted(missing)} not present")
        if not keep and part != "mog.trunk":
            raise ValueError(f"drop_layers {part}: cannot drop every layer")
        mapping = {old: new for new, old in enumerate(keep)}
        if part == "mog.trunk":  # the final RMSNorm sits after the trunk layers in the Sequential
            mapping[len(entries)] = len(keep)
        s = _renumber(s, prefix, mapping)
        entries[:] = [entries[i] for i in keep]
    return s, {"layout": lay}


def _cut_attn(s, lay, p, o, kv_kept, q_kept):
    qpk = lay["q_per_kv"][p]
    i = _pos(lay[p], o, f"{p}.{o}")
    e = lay[p][i]
    bad = [h for h in q_kept if h // qpk not in kv_kept]
    if bad:
        raise ValueError(f"{p}.{o}: query heads {bad} need their kv group kept")
    kv_pos = _sel(e["kv"], kv_kept, f"{p}.{o} kv")
    q_pos = _sel(e["q"], q_kept, f"{p}.{o} q")
    pre, hd = f"{p}.layers.{i}.attn", lay["head_dim"][p]
    s[f"{pre}.q_proj.weight"] = _rows(s[f"{pre}.q_proj.weight"], _block_idx(q_pos, hd))
    s[f"{pre}.k_proj.weight"] = _rows(s[f"{pre}.k_proj.weight"], _block_idx(kv_pos, hd))
    s[f"{pre}.v_proj.weight"] = _rows(s[f"{pre}.v_proj.weight"], _block_idx(kv_pos, hd))
    s[f"{pre}.output_proj.weight"] = _rows(s[f"{pre}.output_proj.weight"], _block_idx(q_pos, hd), 1)
    e["kv"] = [e["kv"][j] for j in kv_pos]
    e["q"] = [e["q"][j] for j in q_pos]


def _mlp_keys(lay, key) -> tuple[str, list[str], str, dict]:
    p, o = _part_of(key)
    if p == "mimi_tr":
        i = _pos(lay["mimi_tr"], o, key)
        pre = f"{MIMI_TR}.{i}"
        return pre, [f"{pre}.linear1.weight"], f"{pre}.linear2", lay["mimi_tr"][i]
    if p == "mog.trunk":
        i = _pos(lay["mog"]["trunk"], o, key)
        pre = f"mog_head.mlp.{i}"
        return pre, [f"{pre}.gate_proj.weight", f"{pre}.up_proj.weight"], f"{pre}.down_proj", lay["mog"]["trunk"][i]
    i = _pos(lay[p], o, key)
    pre = f"{p}.layers.{i}.mlp"
    return pre, [f"{pre}.w1.weight", f"{pre}.w3.weight"], f"{pre}.w2", lay[p][i]


def _down_key(lay, key) -> str:
    return _mlp_keys(lay, key)[2]


def _cut_mlp(s, lay, key, kept):
    _, ups, down, e = _mlp_keys(lay, key)
    pos = _sel(e["mlp"], kept, key)
    for k in ups:
        s[k] = _rows(s[k], pos)
    s[f"{down}.weight"] = _rows(s[f"{down}.weight"], pos, 1)
    e["mlp"] = [e["mlp"][i] for i in pos]


# ---------------------------------------------------------------- install

def _linear(i: int, o: int, like: nn.Linear, bias: bool = False) -> nn.Linear:
    w = like.weight
    return nn.Linear(i, o, bias=bias, device=w.device, dtype=w.dtype)


def _ragged_forward(self, x, y=None, *, mask=None, input_pos=None):
    """torchtune MultiHeadAttention.forward with any kept query heads per kept kv group:
    k/v are gathered per query head (`q_group`) instead of expanded uniformly."""
    b, s_x, _ = x.shape
    if self.num_heads == 0:
        return x.new_zeros(b, s_x, self.output_proj.out_features)
    q = self.q_proj(x).view(b, s_x, self.num_heads, self.head_dim)
    if self.pos_embeddings is not None:
        q = self.pos_embeddings(q, input_pos=input_pos)
    q = q.transpose(1, 2)
    if self.q_norm is not None:
        q = self.q_norm(q)
    if y is None:
        k, v = self.kv_cache.k_cache, self.kv_cache.v_cache
    else:
        s_y = y.shape[1]
        k = self.k_proj(y).view(b, s_y, self.num_kv_heads, self.head_dim)
        if self.pos_embeddings is not None:
            k = self.pos_embeddings(k, input_pos=input_pos)
        v = self.v_proj(y).view(b, s_y, self.num_kv_heads, self.head_dim)
        k = k.index_select(2, self.q_group).transpose(1, 2)
        v = v.index_select(2, self.q_group).transpose(1, 2)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if self.kv_cache is not None and self.cache_enabled:
            k, v = self.kv_cache.update(k, v)
    out = self._attention_call(q, k, v, mask=mask, dropout_p=0.0,
                               is_causal=self.kv_cache is None and mask is None and self.is_causal)
    return self.output_proj(out.transpose(1, 2).contiguous().view(b, s_x, -1))


class RowMapEmbedding(nn.Module):
    """An embedding table holding only kept rows; ids of removed rows read a zero vector."""

    def __init__(self, weight: torch.Tensor, kept: list[int], n_orig: int):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        m = torch.full((n_orig,), len(kept), dtype=torch.long)
        m[torch.tensor(kept, dtype=torch.long)] = torch.arange(len(kept))
        self.register_buffer("row_map", m.to(weight.device), persistent=False)

    def forward(self, ids):
        w = torch.cat([self.weight, self.weight.new_zeros(1, self.weight.shape[1])])
        return F.embedding(self.row_map[ids], w)


def install(g, state: dict, config: dict) -> None:
    """Resize `g` (a fresh, stripped, never-run generator) to `config` and load `state`."""
    if getattr(g, "_installed", False):
        raise RuntimeError("install needs a fresh generator")
    lay = config["layout"]
    m = g.model
    for p in TRANSFORMERS:
        tr = getattr(m, p)
        old = list(tr.layers)
        new = []
        for i, e in enumerate(lay[p]):
            layer = old[e["orig"]]
            a = layer.attn
            qpk = lay["q_per_kv"][p]
            nq, nkv, hd = len(e["q"]), len(e["kv"]), a.head_dim
            ref = a.q_proj
            a.q_proj = _linear(ref.in_features, nq * hd, ref)
            a.k_proj = _linear(ref.in_features, nkv * hd, ref)
            a.v_proj = _linear(ref.in_features, nkv * hd, ref)
            a.output_proj = _linear(nq * hd, a.embed_dim, ref)
            a.num_heads, a.num_kv_heads = nq, nkv
            a.register_buffer("q_group", torch.tensor([e["kv"].index(h // qpk) for h in e["q"]],
                                                      dtype=torch.long, device=ref.weight.device), persistent=False)
            a.forward = types.MethodType(_ragged_forward, a)
            a.kv_cache = None
            mlp, n = layer.mlp, len(e["mlp"])
            bias = f"{p}.layers.{i}.mlp.w2.bias" in state
            mlp.w1 = _linear(mlp.w1.in_features, n, mlp.w1)
            mlp.w3 = _linear(mlp.w3.in_features, n, mlp.w3)
            mlp.w2 = _linear(n, mlp.w2.out_features, mlp.w2, bias=bias)
            new.append(layer)
        tr.layers = nn.ModuleList(new)

    # Mimi decoder transformer
    mt = g.mimi.decoder_transformer.transformer
    old = list(mt.layers)
    new = []
    for i, e in enumerate(lay["mimi_tr"]):
        layer = old[e["orig"]]
        sa, n, hd = layer.self_attn, len(e["heads"]), lay["head_dim"]["mimi_tr"]
        ref = sa.in_projs[0]
        sa.in_projs[0] = _linear(ref.in_features, 3 * n * hd, ref)
        sa.out_projs[0] = _linear(n * hd, sa.out_projs[0].out_features, sa.out_projs[0])
        # a layer with no heads skips attention; its streaming state still needs a nonzero head count
        sa.num_heads, sa.embed_dim = max(n, 1), max(n, 1) * hd
        layer.skip_self_attn = n == 0
        u = len(e["mlp"])
        bias = f"{MIMI_TR}.{i}.linear2.bias" in state
        layer.linear1 = _linear(layer.linear1.in_features, u, layer.linear1)
        layer.linear2 = _linear(u, layer.linear2.out_features, layer.linear2, bias=bias)
        new.append(layer)
    mt.layers = nn.ModuleList(new)

    # palette
    h = m.mog_head
    trunk = [l for l in h.mlp if hasattr(l, "gate_proj")]
    norm = h.mlp[len(trunk)]
    kept = []
    for i, e in enumerate(lay["mog"]["trunk"]):
        l = trunk[e["orig"]]
        u = len(e["mlp"])
        bias = f"mog_head.mlp.{i}.down_proj.bias" in state
        l.gate_proj = _linear(l.gate_proj.in_features, u, l.gate_proj)
        l.up_proj = _linear(l.up_proj.in_features, u, l.up_proj)
        l.down_proj = _linear(u, l.down_proj.out_features, l.down_proj, bias=bias)
        kept.append(l)
    h.mlp = nn.Sequential(*kept, norm)
    C, R = len(lay["mog"]["components"]), len(lay["mog"]["rank"])
    ref = h.proj_logits
    h.proj_logits = _linear(ref.in_features, C, ref)
    h.proj_mus = _linear(ref.in_features, C * R, ref)
    h.low_mat = nn.Parameter(h.low_mat.new_empty(C, h.low_mat.shape[1], R), requires_grad=False)
    h.num_components, h.low_rank = C, R

    # embedding rows
    for name, attr in (("phone_rows", "phone_embeddings"), ("lang_rows", "lang_embeddings")):
        emb = getattr(m, attr)
        n_orig = emb.row_map.numel() if isinstance(emb, RowMapEmbedding) else emb.weight.shape[0]
        if len(lay[name]) != n_orig:
            setattr(m, attr, RowMapEmbedding(emb.weight.new_empty(len(lay[name]), emb.weight.shape[1]),
                                             lay[name], n_orig))

    _load(g, state)
    _setup_caches(g)
    g._installed = True


def _load(g, state):
    gs = {k: v for k, v in state.items() if not k.startswith("mimi.")}
    ms = {k[5:]: v for k, v in state.items() if k.startswith("mimi.")}
    for mod, sd in ((g.model, gs), (g.mimi, ms)):
        own = mod.state_dict()
        extra = set(sd) - set(own)
        missing = {k for k in own if k not in sd}
        if extra or missing:
            raise RuntimeError(f"state/model mismatch: extra {sorted(extra)[:5]} missing {sorted(missing)[:5]}")
        for k, v in sd.items():
            if own[k].shape != v.shape:
                raise RuntimeError(f"{k}: model {tuple(own[k].shape)} vs state {tuple(v.shape)}")
        mod.load_state_dict(sd, strict=True)


def _setup_caches(g):
    from moshi.utils.compile import CUDAGraphed
    from voxtream.utils.sink_attention import PhoneSinkAttention, PhoneSinkAttentionConfig

    m, cfg = g.model, g.config
    for p in TRANSFORMERS:
        for layer in getattr(m, p).layers:
            layer.attn.kv_cache = None
    old = m.phone_sink_attention
    if old is not None:
        c = old.config
        m.phone_sink_attention = PhoneSinkAttention(PhoneSinkAttentionConfig(
            phone_window_size=c.phone_window_size, look_ahead=c.look_ahead,
            num_layers=len(m.phone_former.layers)))
    m.setup_caches(max_batch_size=g.ctx.batch_size, dtype=g.ctx.dtype,
                   phone_cache_len=cfg.phone_cache_len, max_phone_rows=cfg.max_phone_tokens + 1)
    m.prepare_mog_decoding()
    if old is not None and g.ctx.device == "cuda":
        ps = m.phone_sink_attention
        ps.enable_graph(CUDAGraphed(ps._step))
