"""Training-free pruning baselines for the fixed-voice VoXtream3 (cuts in `tts_shrink.load.apply_cuts` format).

Items that can be removed, and their parameter cost:
  head  — a query head of phone/temp/dep_former (q rows + output columns), a Mimi transformer head;
          a kv group goes with its last query head (its k/v rows are then freed too)
  unit  — an MLP unit of any transformer, the Mimi transformer or the palette trunk
  comp  — a palette mixture component (proj_logits row, proj_mus block, low_mat slice)
Ranking is pooled within each kind after dividing every score by its layer's mean score, so no layer
is emptied just because its weights or activations live on a different scale. Each kind gives up
parameters in proportion to its share of the removable parameters.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tts_shrink import load

MIN_COMPONENTS = 8
TR = load.TRANSFORMERS


def _norm_rows(w: torch.Tensor, idx_blocks) -> np.ndarray:
    return np.array([float(w[b].float().norm()) for b in idx_blocks])


def _items(state: dict, config: dict) -> list[dict]:
    """Every removable item of the full model with its cost and magnitude score."""
    lay = config["layout"]
    out = []
    for p in TR:
        hd, qpk = lay["head_dim"][p], lay["q_per_kv"][p]
        for i, e in enumerate(lay[p]):
            pre = f"{p}.layers.{i}"
            q, o = state[f"{pre}.attn.q_proj.weight"], state[f"{pre}.attn.output_proj.weight"]
            d = q.shape[1]
            for h in e["q"]:
                mag = float(q[h * hd:(h + 1) * hd].float().norm() * o[:, h * hd:(h + 1) * hd].float().norm())
                out.append(dict(kind="head", part=f"{p}.{e['orig']}", idx=h, cost=2 * hd * d, mag=mag,
                                group=h // qpk, kv_cost=2 * hd * d / qpk))
            w1, w3, w2 = (state[f"{pre}.mlp.{n}.weight"] for n in ("w1", "w3", "w2"))
            mag = ((w1.float().norm(dim=1) + w3.float().norm(dim=1)) / 2 * w2.float().norm(dim=0)).numpy()
            for u in range(w1.shape[0]):
                out.append(dict(kind="unit", part=f"{p}.{e['orig']}", idx=u, cost=3 * w1.shape[1], mag=float(mag[u])))
    hd = lay["head_dim"]["mimi_tr"]
    for i, e in enumerate(lay["mimi_tr"]):
        pre = f"{load.MIMI_TR}.{i}"
        w_in, w_out = state[f"{pre}.self_attn.in_projs.0.weight"], state[f"{pre}.self_attn.out_projs.0.weight"]
        n = len(e["heads"]) * hd
        d = w_in.shape[1]
        for h in e["heads"]:
            rows = [t * n + r for t in range(3) for r in range(h * hd, (h + 1) * hd)]
            mag = float(w_in[rows].float().norm() * w_out[:, h * hd:(h + 1) * hd].float().norm())
            out.append(dict(kind="head", part=f"mimi_tr.{e['orig']}", idx=h, cost=4 * hd * d, mag=mag))
        l1, l2 = state[f"{pre}.linear1.weight"], state[f"{pre}.linear2.weight"]
        mag = (l1.float().norm(dim=1) * l2.float().norm(dim=0)).numpy()
        for u in range(l1.shape[0]):
            out.append(dict(kind="unit", part=f"mimi_tr.{e['orig']}", idx=u, cost=2 * l1.shape[1], mag=float(mag[u])))
    for i, e in enumerate(lay["mog"]["trunk"]):
        pre = f"mog_head.mlp.{i}"
        g_, u_, d_ = (state[f"{pre}.{n}.weight"] for n in ("gate_proj", "up_proj", "down_proj"))
        mag = ((g_.float().norm(dim=1) + u_.float().norm(dim=1)) / 2 * d_.float().norm(dim=0)).numpy()
        for u in range(g_.shape[0]):
            out.append(dict(kind="unit", part=f"mog.trunk.{e['orig']}", idx=u, cost=3 * g_.shape[1], mag=float(mag[u])))
    R = len(lay["mog"]["rank"])
    pm, lm, pl = state["mog_head.proj_mus.weight"], state["mog_head.low_mat"], state["mog_head.proj_logits.weight"]
    for c in lay["mog"]["components"]:
        mag = float(pm[c * R:(c + 1) * R].float().norm() * lm[c].float().norm())
        out.append(dict(kind="comp", part="mog", idx=c, cost=pl.shape[1] + R * pm.shape[1] + lm.shape[1] * R, mag=mag))
    return out


def _activity_score(it: dict, stats: list[dict]) -> float:
    vals = []
    for st in stats:
        if it["kind"] == "unit":
            vals.append(float(st[f"{it['part']}.mlp.mean_abs"][it["idx"]]))
        elif it["kind"] == "head":
            vals.append(float(st[f"{it['part']}.head.out_norm"][it["idx"]]))
        else:
            vals.append(float(st["mog.component.count"][it["idx"]]) + 1e-6 * it["mag"])
    return float(np.mean(vals))


def _layer_normalize(items, key):
    by = defaultdict(list)
    for it in items:
        by[(it["kind"], it["part"])].append(it)
    for group in by.values():
        m = np.mean([it[key] for it in group]) or 1.0
        for it in group:
            it["score"] = it[key] / m


def _cuts_from_removed(config, removed: list[dict]) -> dict:
    lay = config["layout"]
    rem = defaultdict(set)
    for it in removed:
        rem[(it["kind"], it["part"])].add(it["idx"])
    cuts: dict = {}
    for p in TR:
        qpk = lay["q_per_kv"][p]
        for e in lay[p]:
            key = f"{p}.{e['orig']}"
            if ("head", key) in rem:
                q = [h for h in e["q"] if h not in rem[("head", key)]]
                kv = sorted({h // qpk for h in q})
                cuts.setdefault("q", {})[key] = q
                cuts.setdefault("kv", {})[key] = kv
            if ("unit", key) in rem:
                cuts.setdefault("mlp", {})[key] = [u for u in e["mlp"] if u not in rem[("unit", key)]]
    for e in lay["mimi_tr"]:
        key = f"mimi_tr.{e['orig']}"
        if ("head", key) in rem:
            cuts.setdefault("heads", {})[key] = [h for h in e["heads"] if h not in rem[("head", key)]]
        if ("unit", key) in rem:
            cuts.setdefault("mlp", {})[key] = [u for u in e["mlp"] if u not in rem[("unit", key)]]
    for e in lay["mog"]["trunk"]:
        key = f"mog.trunk.{e['orig']}"
        if ("unit", key) in rem:
            cuts.setdefault("mlp", {})[key] = [u for u in e["mlp"] if u not in rem[("unit", key)]]
    if ("comp", "mog") in rem:
        cuts["mog_components"] = [c for c in lay["mog"]["components"] if c not in rem[("comp", "mog")]]
    return cuts


def merge_cuts(a: dict, b: dict) -> dict:
    out = json.loads(json.dumps(a))
    for k, v in b.items():
        if isinstance(v, dict):
            out.setdefault(k, {}).update(v)
        elif k == "drop_layers":
            for part, ls in v.items():
                out.setdefault(k, {}).setdefault(part, []).extend(ls)
        else:
            out[k] = v
    return out


def _prune_to(state, config, fraction, n_full, ranked_items, base_cuts=None) -> dict:
    """Remove the lowest-scored items of each kind, in proportion to each kind's removable share,
    until the cut model has at most fraction * n_full parameters."""
    base_cuts = base_cuts or {}
    s0, c0 = load.apply_cuts(state, config, base_cuts) if base_cuts else (state, config)
    present = _present(c0)
    items = [it for it in ranked_items if (it["kind"], it["part"], it["idx"]) in present]
    target = fraction * n_full
    by = defaultdict(list)
    for it in items:
        by[it["kind"]].append(it)
    for k in by:
        by[k].sort(key=lambda it: it["score"])
    total = sum(it["cost"] for it in items)
    removed: list[dict] = []
    share = 1.0
    cur = load.count_params(s0)
    for _ in range(40):
        need = cur - target
        if need <= 0:
            break
        for k, lst in by.items():
            kind_total = sum(it["cost"] for it in lst)
            budget = need * kind_total / max(total, 1) * share
            floor = MIN_COMPONENTS if k == "comp" else 0
            while budget > 0 and len(lst) > floor:
                it = lst.pop(0)
                removed.append(it)
                budget -= it["cost"]
        cuts = merge_cuts(base_cuts, _cuts_from_removed(c0, removed))
        cur = load.count_params(load.apply_cuts(state, config, cuts)[0])
        share = 0.5
    return merge_cuts(base_cuts, _cuts_from_removed(c0, removed))


def _present(config) -> set:
    lay = config["layout"]
    out = set()
    for p in TR:
        for e in lay[p]:
            out |= {("head", f"{p}.{e['orig']}", h) for h in e["q"]}
            out |= {("unit", f"{p}.{e['orig']}", u) for u in e["mlp"]}
    for e in lay["mimi_tr"]:
        out |= {("head", f"mimi_tr.{e['orig']}", h) for h in e["heads"]}
        out |= {("unit", f"mimi_tr.{e['orig']}", u) for u in e["mlp"]}
    for e in lay["mog"]["trunk"]:
        out |= {("unit", f"mog.trunk.{e['orig']}", u) for u in e["mlp"]}
    out |= {("comp", "mog", c) for c in lay["mog"]["components"]}
    return out


def ranked(method: str, state, config, stats: list[dict]) -> list[dict]:
    items = _items(state, config)
    if method == "magnitude":
        _layer_normalize(items, "mag")
    elif method == "activity":
        for it in items:
            it["act"] = _activity_score(it, stats)
        _layer_normalize(items, "act")
    else:
        raise ValueError(method)
    return items


def cuts_for(method: str, fraction: float, stats: list[dict], state: dict, config: dict,
             measure=None, cache: Path | None = None) -> dict:
    """Cuts for `method` at `fraction` of the fixed-voice model. `stats`: activity statistics to rank by
    (Farsi practice; Target 1 adds English-in-Farsi practice, weighted equally)."""
    n_full = load.count_params(state)
    if method in ("magnitude", "activity"):
        return _prune_to(state, config, fraction, n_full, ranked(method, state, config, stats))
    if method == "palette_trim":
        return palette_trim(stats, config)
    if method == "layer_importance":
        drops = layer_order(state, config, measure, cache)
        layers = layer_params(state, config)
        target = fraction * n_full
        chosen, cur = [], n_full
        for d in drops:
            if cur - layers[d] < target:
                break
            chosen.append(d)
            cur -= layers[d]
        base = {"drop_layers": _group_drops(chosen)}
        return _prune_to(state, config, fraction, n_full, ranked("activity", state, config, stats), base)
    raise ValueError(method)


def palette_trim(stats: list[dict], config: dict) -> dict:
    lay = config["layout"]
    comp = sum(st["mog.component.count"] for st in stats)
    phone = sum(st["phone_rows.count"] for st in stats)
    lang = sum(st["lang_rows.count"] for st in stats)
    return {"mog_components": [c for c in lay["mog"]["components"] if comp[c] > 0],
            "phone_rows": [r for r in lay["phone_rows"] if phone[r] > 0],
            "lang_rows": [r for r in lay["lang_rows"] if lang[r] > 0]}


LAYER_PARTS = (("phone_former", 6), ("temp_former", 12), ("dep_former", 2), ("mimi_tr", 8))


def all_layers() -> list[str]:
    return [f"{p}.{i}" for p, n in LAYER_PARTS for i in range(n)]


def _group_drops(names: list[str]) -> dict:
    out = defaultdict(list)
    for n in names:
        p, i = n.rsplit(".", 1)
        out[p].append(int(i))
    return dict(out)


def layer_params(state, config) -> dict[str, int]:
    n = load.count_params(state)
    return {name: n - load.count_params(load.apply_cuts(state, config, {"drop_layers": _group_drops([name])})[0])
            for name in all_layers()}


BUDGET = 60
UNDO_RISE = 0.02


def layer_order(state, config, measure, cache: Path | None) -> list[str]:
    """28 single-layer drops measured with `measure(cuts) -> harm` (practice CER, plus English misses for
    Target 1), then cumulative drops in order of least harm, undoing any that raises harm by > 2 points,
    until BUDGET measurements are used. Returns the accepted drops in order (cached)."""
    if cache is not None and Path(cache).exists():
        return json.loads(Path(cache).read_text())["accepted"]
    calls = 0
    base = measure({})
    calls += 1
    single = {}
    for name in all_layers():
        single[name] = measure({"drop_layers": _group_drops([name])})
        calls += 1
    order = sorted(single, key=single.get)
    accepted, cur = [], base
    sizes = dict(LAYER_PARTS)
    for name in order:
        if calls >= BUDGET:
            break
        part = name.rsplit(".", 1)[0]
        if sum(a.rsplit(".", 1)[0] == part for a in accepted) + 1 >= sizes[part]:
            continue  # never drop every layer of a part
        h = measure({"drop_layers": _group_drops(accepted + [name])})
        calls += 1
        if h - cur <= UNDO_RISE:
            accepted.append(name)
            cur = h
    if cache is not None:
        Path(cache).write_text(json.dumps({"base": base, "single": single, "accepted": accepted, "calls": calls}, indent=1))
    return accepted
