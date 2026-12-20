"""Audit and score an editor's shrink.py: python -m whisper_shrink.score_edit <run> [fractions...]"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from whisper_shrink import load
from whisper_shrink.activity import compensation
from whisper_shrink.make_ws import TEMPLATE

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ART = HERE / "artifacts"
FRACTIONS = (0.75, 0.50, 0.33, 0.25)
FORBIDDEN = re.compile(r"torch\.optim|backward\(|\.grad\b|lstsq|pinv|(?<![\w.])solve\(|linalg\.solve|LinearRegression|Ridge|soundfile|librosa"
                       r"|wave\.|np\.load|torch\.load|open\(|read_text\(|read_bytes\(")
# no editor script may reach the harness, the audio or the data folder (measurements go through tools/measure.py)
HARNESS = re.compile(r"whisper_shrink\.(eval|data|decode|activity|load|measure_cli|score_edit|run)\b"
                     r"|from whisper_shrink import|load_audio|soundfile|librosa|torchaudio|data[\\/]whisper_shrink")
AUDIT_V = 2
FITTING = re.compile(r"torch\.optim|backward\(|lstsq|pinv|linalg\.solve|LinearRegression|Ridge|scipy\.optimize")


class Nondeterministic(RuntimeError):
    pass


def _harness(ws: Path) -> dict:
    return json.loads((ws / "tools" / "_harness.json").read_text(encoding="utf-8"))


def audit_static(ws: Path) -> dict:
    """shrink.py forbidden patterns, fitting anywhere in the editor's scripts, tools untouched, call log within budget."""
    ws = Path(ws)
    problems = []
    src = (ws / "shrink.py").read_text(encoding="utf-8")
    for line_no, line in enumerate(src.splitlines(), 1):
        code = line.split("#", 1)[0]
        for m in FORBIDDEN.finditer(code):
            if m.group(0) in ("open(", "read_text(", "read_bytes(") and "cuts.json" in code:
                continue
            problems.append(f"shrink.py:{line_no}: {m.group(0)}")
    for p in ws.rglob("*.py"):
        if "tools" in p.relative_to(ws).parts or p.name == "shrink.py":
            continue
        for m in FITTING.finditer(p.read_text(encoding="utf-8", errors="ignore")):
            problems.append(f"{p.relative_to(ws)}: {m.group(0)}")
    for p in [*ws.rglob("*.py"), *ws.rglob("*.sh")]:
        if "tools" in p.relative_to(ws).parts:
            continue
        for m in HARNESS.finditer(p.read_text(encoding="utf-8", errors="ignore")):
            problems.append(f"{p.relative_to(ws)}: reaches the harness or audio: {m.group(0)}")
    for t in (TEMPLATE / "tools").glob("*.py"):
        if not (ws / "tools" / t.name).exists() or (ws / "tools" / t.name).read_bytes() != t.read_bytes():
            problems.append(f"tools/{t.name} differs from the template")
    log = Path(_harness(ws)["call_log"])
    calls = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
    if calls > _harness(ws)["budget"]:
        problems.append(f"call log has {calls} calls")
    return {"ok": not problems, "problems": problems, "measure_calls": calls}


def _cuts_from_layout(cfg0: dict, cfg1: dict) -> dict:
    """The pure structural cuts (no bias_add) that turn cfg0's layout into cfg1's."""
    L0, L1 = cfg0["layout"], cfg1["layout"]
    cuts = {"drop_layers": {}, "heads": {}, "ffn": {}}
    for part in ("encoder", "decoder"):
        kept = {e["orig"]: e for e in L1[part]}
        cuts["drop_layers"][part] = [e["orig"] for e in L0[part] if e["orig"] not in kept]
        for e in L1[part]:
            o = e["orig"]
            if part == "encoder":
                cuts["heads"][f"encoder.{o}.self"] = e["heads"]
            else:
                cuts["heads"][f"decoder.{o}.self"] = e["self_heads"]
                cuts["heads"][f"decoder.{o}.cross"] = e["cross_heads"]
            cuts["ffn"][f"{part}.{o}"] = e["ffn"]
    if L1["vocab"] is not None:
        cuts["vocab"] = L1["vocab"]
    return cuts


def audit_outputs(state0, cfg0, state1, cfg1, stats) -> dict:
    """Compare every output tensor with the plain structural slice of the original.
    fc2 biases may differ only by the ffn_mean compensation for that layer's removed units (fails otherwise);
    any other changed tensor is listed (hand-set values must be explained in NOTES.md)."""
    ref, ref_cfg = load.apply_cuts(state0, copy.deepcopy(cfg0), _cuts_from_layout(cfg0, cfg1))
    problems, modified = [], []
    bad = sorted(k for k in set(ref_cfg) | set(cfg1) if k != "layout" and ref_cfg.get(k) != cfg1.get(k))
    if bad:
        problems.append(f"config changed beyond the cut: {bad[:5]}")
    if set(ref) != set(state1):
        problems.append(f"tensor names differ: {sorted(set(ref) ^ set(state1))[:5]}")
    pos = {part: {p: e for p, e in enumerate(cfg1["layout"][part])} for part in ("encoder", "decoder")}
    W = cfg0["encoder_ffn_dim"]
    for k in sorted(set(ref) & set(state1)):
        a, b = ref[k], state1[k]
        if a.shape != b.shape:
            problems.append(f"{k}: shape {tuple(b.shape)} != {tuple(a.shape)}")
            continue
        if torch.equal(a, b):
            continue
        m = re.fullmatch(r"model\.(encoder|decoder)\.layers\.(\d+)\.fc2\.bias", k)
        if m:
            e = pos[m.group(1)][int(m.group(2))]
            removed = sorted(set(range(W)) - set(e["ffn"]))
            comp = compensation(state0, stats, f"{m.group(1)}.{e['orig']}", removed) if removed else np.zeros(a.shape[0])
            want = a.float().cpu().numpy() + comp
            if not np.allclose(b.float().cpu().numpy(), want, atol=2e-3):
                problems.append(f"{k}: bias change is not the ffn_mean compensation for its removed units")
            continue
        modified.append(k)
    return {"ok": not problems, "problems": problems, "modified_tensors": modified}


def _import_shrink(ws: Path):
    spec = importlib.util.spec_from_file_location(f"shrink_{ws.name}_{time.time_ns()}", ws / "shrink.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hash(state, cfg) -> str:
    h = hashlib.sha256(json.dumps({k: v for k, v in cfg.items()}, sort_keys=True, default=str).encode())
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_shrink(ws: Path, fraction: float, full=None):
    """Run shrink twice on fresh copies; the two outputs must hash the same.

    Only one output is alive at a time: run 1 is hashed and dropped before run 2, so the GPU never
    holds two cut models next to the full one (that spilled an 8 GB card into system memory)."""
    state, cfg = full if full is not None else load.load_full()

    def once():
        mod = _import_shrink(Path(ws))
        return mod.shrink(dict(state), copy.deepcopy(cfg), fraction)

    s1, c1 = once()
    h1 = _hash(s1, c1)
    del s1, c1
    gc.collect()
    torch.cuda.empty_cache()
    s2, c2 = once()
    if _hash(s2, c2) != h1:
        raise Nondeterministic(f"shrink({fraction}) gave two different results")
    return s2, c2


def _edit_hash(ws: Path) -> str:
    return hashlib.sha256((ws / "shrink.py").read_bytes() + (ws / "cuts.json").read_bytes()).hexdigest()[:16]


def score(ws: Path, fractions=None, items=None, full=None) -> dict:
    from whisper_shrink import data, eval as ev

    ws = Path(ws)
    run = _harness(ws)["run"]
    eh = _edit_hash(ws)
    test = items is None
    items = data.test_items() if test else items
    cache = ART / f"edit_{run}.json"
    out = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if out.get("edit_hash") != eh or out.get("items") != data.split_hash(items):
        out = {"run": run, "edit_hash": eh, "items": data.split_hash(items), "fractions": {}}
    if fractions is None:
        fractions = list(FRACTIONS) + list(getattr(_import_shrink(ws), "EXTRA_FRACTIONS", []))
    state, cfg = full if full is not None else load.load_full()
    n0 = load.count_params(state)
    # the harness's own statistics, never the editor-writable copy in the workspace
    from whisper_shrink import activity

    stats = activity.collect(data.practice_items(), "fa_practice")
    for f in fractions:
        key = str(f)
        if key in out["fractions"]:
            if out["fractions"][key].get("audit_v") != AUDIT_V:     # re-audit an older result without rescoring
                s1, c1 = run_shrink(ws, f, full=(state, cfg))
                out["fractions"][key].update(audit=audit_outputs(state, cfg, s1, c1, stats), audit_v=AUDIT_V)
                del s1, c1
                gc.collect()
                torch.cuda.empty_cache()
                ART.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            continue
        s1, c1 = run_shrink(ws, f, full=(state, cfg))
        a = audit_outputs(state, cfg, s1, c1, stats)
        gc.collect()
        torch.cuda.empty_cache()  # the audit's reference copy must not stay reserved while decoding
        n = load.count_params(s1)
        sw = load.load_shrunk(s1, c1)
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        r = ev.score_set(sw, items, f"edit_{run}_{eh}_{key}")
        sec = time.time() - t
        out["fractions"][key] = {
            "params": n, "fraction": n / n0, "within_target": n <= (f + 0.01) * n0,
            "bytes": int(sum(v.numel() * v.element_size() for v in s1.values())),
            "cer": r["cer"], "wer": r["wer"], "per_item": r["per_item"], "hyp": r["hyp"],
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "sec_per_clip": sec / len(items), "audit": a, "audit_v": AUDIT_V}
        del sw, s1
        torch.cuda.empty_cache()
        ART.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    st = audit_static(ws)
    outs = [v["audit"] for v in out["fractions"].values()]
    out["audit"] = {"ok": st["ok"] and all(a["ok"] for a in outs), "static": st,
                    "output_problems": sorted({p for a in outs for p in a["problems"]}),
                    "modified_tensors": sorted({p for a in outs for p in a["modified_tensors"]})}
    ART.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    fr = [float(x) for x in sys.argv[2:]] or None
    r = score(HERE / f"editor_ws_{run}", fractions=fr)
    for k, v in r["fractions"].items():
        print(k, f"params {v['params']:,} ({v['fraction']:.3f})", "within" if v["within_target"] else "OVER",
              f"CER {100 * v['cer']:.2f}%")
    print("audit ok:", r["audit"]["ok"], r["audit"]["output_problems"][:5], r["audit"]["static"]["problems"][:5])
