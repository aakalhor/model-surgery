"""Training-free pruning baselines. Every method returns cuts in the apply_cuts format (original indices)."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from whisper_shrink import decode, load

HEAD_P = 4 * 64 * 1280 + 2 * 64   # q,k,v rows + out_proj cols + q,v bias
UNIT_P = 1280 + 1 + 1280          # fc1 row + fc1 bias + fc2 col
ART = Path(__file__).resolve().parent.parent / "artifacts"
LI_CACHE = ART / "layer_importance.json"


def _blocks(cfg):
    """(stat key, part, orig layer, kind, state prefix) for every attention block present."""
    out = []
    for p, e in enumerate(cfg["layout"]["encoder"]):
        out.append((f"encoder.{e['orig']}.self", "encoder", e["orig"], "self", f"model.encoder.layers.{p}.self_attn"))
    for p, e in enumerate(cfg["layout"]["decoder"]):
        out.append((f"decoder.{e['orig']}.self", "decoder", e["orig"], "self", f"model.decoder.layers.{p}.self_attn"))
        out.append((f"decoder.{e['orig']}.cross", "decoder", e["orig"], "cross", f"model.decoder.layers.{p}.encoder_attn"))
    return out


def _ffns(cfg):
    return [(f"{part}.{e['orig']}", part, e["orig"], f"model.{part}.layers.{p}")
            for part in ("encoder", "decoder") for p, e in enumerate(cfg["layout"][part])]


def _magnitude_scores(state, cfg):
    heads, units = [], []
    for key, _, _, _, pre in _blocks(cfg):
        q, k, v = (state[f"{pre}.{n}.weight"].float() for n in ("q_proj", "k_proj", "v_proj"))
        o = state[f"{pre}.out_proj.weight"].float()
        H = q.shape[0] // 64
        for h in range(H):
            s = slice(h * 64, (h + 1) * 64)
            n = (q[s].pow(2).sum() + k[s].pow(2).sum() + v[s].pow(2).sum() + o[:, s].pow(2).sum()).sqrt()
            heads.append((float(n), key, h))
    for key, _, _, pre in _ffns(cfg):
        n = state[f"{pre}.fc1.weight"].float().norm(dim=1) * state[f"{pre}.fc2.weight"].float().norm(dim=0)
        units += [(float(x), key, j) for j, x in enumerate(n.tolist())]
    return heads, units


def _activity_scores(stats, cfg):
    heads, units = [], []
    for key, _, _, _, _ in _blocks(cfg):
        heads += [(float(x), key, h) for h, x in enumerate(stats[f"{key}.head.out_norm"])]
    for key, _, _, _ in _ffns(cfg):
        units += [(float(x), key, j) for j, x in enumerate(stats[f"{key}.ffn.mean_abs"])]
    return heads, units


def _remove_smallest(heads, units, need: int, cfg, cuts=None) -> dict:
    """Remove the lowest-scoring heads and units, split in proportion to each type's parameter share."""
    cuts = cuts or {}
    ht, ut = len(heads) * HEAD_P, len(units) * UNIT_P
    k_h = min(len(heads), round(need * ht / (ht + ut) / HEAD_P))
    k_u = min(len(units), max(0, math.ceil((need - k_h * HEAD_P) / UNIT_P)))
    gone_h = {(key, h) for _, key, h in sorted(heads)[:k_h]}
    gone_u = {(key, j) for _, key, j in sorted(units)[:k_u]}
    for key, part, orig, kind, _ in _blocks(cfg):
        cur = cfg["layout"][part][[e["orig"] for e in cfg["layout"][part]].index(orig)]
        have = cur["heads"] if part == "encoder" else cur[f"{kind}_heads"]
        if any((key, h) in gone_h for h in have):
            cuts.setdefault("heads", {})[key] = [h for h in have if (key, h) not in gone_h]
    for key, part, orig, _ in _ffns(cfg):
        cur = cfg["layout"][part][[e["orig"] for e in cfg["layout"][part]].index(orig)]
        if any((key, j) in gone_u for j in cur["ffn"]):
            cuts.setdefault("ffn", {})[key] = [j for j in cur["ffn"] if (key, j) not in gone_u]
    return cuts


def _practice_cer(state, cfg, name: str) -> float:
    from whisper_shrink import data, eval as ev

    return ev.score_set(load.load_shrunk(state, cfg), data.practice_items(), name)["cer"]


def layer_importance(state, cfg) -> dict[str, float]:
    got = json.loads(LI_CACHE.read_text()) if LI_CACHE.exists() else {}
    for part in ("encoder", "decoder"):
        for e in cfg["layout"][part]:
            key = f"{part}.{e['orig']}"
            if key not in got:
                s2, c2 = load.apply_cuts(state, copy.deepcopy(cfg), {"drop_layers": {part: [e["orig"]]}})
                got[key] = _practice_cer(s2, c2, f"li_{part}{e['orig']}")
                LI_CACHE.parent.mkdir(parents=True, exist_ok=True)
                LI_CACHE.write_text(json.dumps(got, indent=1))
                torch.cuda.empty_cache()
    return got


def _layer_params(state, part, pos) -> int:
    pre = f"model.{part}.layers.{pos}."
    return sum(v.numel() for k, v in state.items() if k.startswith(pre))


def cuts_for(method: str, fraction: float, stats, state=None, cfg=None) -> dict:
    if state is None:
        state, cfg = load.load_full()
    n0 = load.count_params(state)
    target = fraction * n0
    if method == "vocab_trim":
        keep = set(int(i) for i in np.nonzero(stats["tokens.count"])[0]) | set(decode.special_ids())
        return {"vocab": sorted(keep)}
    if method == "activity_comp":
        # the editors' free tools: the vocabulary cut and the ffn_mean bias formula, then activity ranking
        from whisper_shrink import activity

        cuts = cuts_for("vocab_trim", 1.0, stats, state=state, cfg=cfg)
        s1, c1 = load.apply_cuts(state, copy.deepcopy(cfg), cuts)
        heads, units = _activity_scores(stats, c1)
        cuts = _remove_smallest(heads, units, int(math.ceil(load.count_params(s1) - target)), c1, cuts)
        W = cfg["encoder_ffn_dim"]
        cuts["bias_add"] = {f"{k}.fc2": activity.compensation(state, stats, k, sorted(set(range(W)) - set(kept)))
                            for k, kept in cuts.get("ffn", {}).items()}
        return cuts
    if method in ("magnitude", "activity"):
        heads, units = _magnitude_scores(state, cfg) if method == "magnitude" else _activity_scores(stats, cfg)
        return _remove_smallest(heads, units, int(math.ceil(n0 - target)), cfg)
    if method == "layer_importance":
        imp = layer_importance(state, cfg)
        size = {f"{part}.{e['orig']}": _layer_params(state, part, p)
                for part in ("encoder", "decoder") for p, e in enumerate(cfg["layout"][part])}
        n, drop = n0, {"encoder": [], "decoder": []}
        for key in sorted(imp, key=imp.get):       # least harmful first; stop before going under target
            if n - size[key] < target:
                break
            part, i = key.split(".")
            drop[part].append(int(i))
            n -= size[key]
        cuts = {"drop_layers": {k: v for k, v in drop.items() if v}}
        if n > target:                              # top up inside the remaining layers with `activity`
            _, c2 = load.apply_cuts(state, copy.deepcopy(cfg), cuts)
            heads, units = _activity_scores(stats, c2)
            extra = _remove_smallest(heads, units, int(math.ceil(n - target)), c2)
            cuts.update(extra)
        return cuts
    raise ValueError(method)
