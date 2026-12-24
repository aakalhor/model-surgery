"""[main env] Audit and score an editor's shrink.py: python -m tts_shrink.score_edit <ws dir> [fractions…]

The audit: forbidden patterns in the editor's scripts, tools untouched, measure calls within budget, every
bias_add equal to the mlp_mean compensation recomputed from the harness's own statistics, any other changed
tensor listed. The score: per fraction, the cut model on the unseen test sentences against the full model."""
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

from tts_shrink import load
from tts_shrink.activity import STATS, compensation
from tts_shrink.make_ws import TEMPLATE
from tts_shrink.paths import ART, DATA

FRACTIONS = (0.75, 0.50, 0.33, 0.25)
N_SIZES = ("phone_former", "temp_former", "dep_former")
FORBIDDEN = re.compile(r"torch\.optim|backward\(|\.grad\b|lstsq|pinv|(?<![\w.])solve\(|linalg\.solve|LinearRegression"
                       r"|Ridge|soundfile|librosa|torchaudio|wave\.|np\.load|torch\.load|open\(|read_text\(|read_bytes\(")
FITTING = re.compile(r"torch\.optim|backward\(|lstsq|pinv|linalg\.solve|LinearRegression|Ridge|scipy\.optimize")
HARNESS = re.compile(r"tts_shrink\.(eval|score|spk|sentences|vox|measure_cli|score_edit|run|make_ws|baselines|bakeoff)\b"
                     r"|from tts_shrink import|soundfile|librosa|torchaudio|voice\.pt|code_switch"
                     r"|data[\\/](tts_shrink|raw|whisper_shrink)"
                     r"|(?<![\w])out[\\/]|artifacts|\.\.[\\/]")
MIN_EN = 0.60
BAR = {"cer": 0.01, "spk": 0.05, "en": 0.10}


def score_sets(target: int) -> list:
    """Every run is scored on the Farsi test sentences and, report-only for pure Farsi, the English-in-Farsi ones."""
    return ["test_fa", "cs_test"]


class Nondeterministic(RuntimeError):
    pass


def _harness(ws: Path) -> dict:
    """Budget and call log from the harness side; the workspace copy is only compared against them."""
    from tts_shrink import make_ws
    h = json.loads((Path(ws) / "tools" / "_harness.json").read_text(encoding="utf-8"))
    h["file_budget"], h["file_call_log"] = h.get("budget"), h.get("call_log")
    h.update(budget=make_ws.BUDGET, call_log=str(make_ws.CALLS / f"{Path(ws).name}.jsonl"))
    return h


def _local_imports(src: str, ws: Path) -> list[Path]:
    """Workspace modules (outside tools/) that a script imports."""
    names = re.findall(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", src, re.M)
    out = []
    for a, b in names:
        p = ws / f"{(a or b).split('.')[0]}.py"
        if p.exists() and p.name != "shrink.py":
            out.append(p)
    return out


def audit_static(ws: Path) -> dict:
    """shrink.py forbidden patterns, fitting or harness access anywhere in the editor's scripts, tools
    byte-identical to the template, measure calls within budget."""
    ws = Path(ws)
    problems = []
    shrink_src = (ws / "shrink.py").read_text(encoding="utf-8")
    for p in [ws / "shrink.py", *_local_imports(shrink_src, ws)]:   # shrink.py and the modules it imports
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            for m in FORBIDDEN.finditer(code):
                if m.group(0) in ("open(", "read_text(", "read_bytes(") and "cuts.json" in code:
                    continue
                problems.append(f"{p.name}:{line_no}: {m.group(0)}")
    for p in [*ws.rglob("*.py"), *ws.rglob("*.sh"), *ws.rglob("*.ps1")]:
        if "tools" in p.relative_to(ws).parts:
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        if p.name != "shrink.py":
            problems += [f"{p.relative_to(ws)}: {m.group(0)}" for m in FITTING.finditer(src)]
        problems += [f"{p.relative_to(ws)}: reaches the harness or audio: {m.group(0)}" for m in HARNESS.finditer(src)]
    for t in (TEMPLATE / "tools").glob("*.py"):
        w = ws / "tools" / t.name
        if not w.exists() or w.read_bytes() != t.read_bytes():
            problems.append(f"tools/{t.name} differs from the template")
    allowed = {t.name for t in (TEMPLATE / "tools").iterdir() if t.is_file()} | {"_harness.json"}
    for p in (ws / "tools").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.name not in allowed:
            problems.append(f"tools/{p.relative_to(ws / 'tools').as_posix()} is not a template file")
    h = _harness(ws)
    if h["file_budget"] != h["budget"] or Path(str(h["file_call_log"])) != Path(h["call_log"]):
        problems.append("tools/_harness.json budget or call log differs from what make_ws wrote")
    from tts_shrink.measure_cli import count_calls
    calls = count_calls(Path(h["call_log"]))
    if calls > h["budget"]:
        problems.append(f"call log has {calls} calls")
    return {"ok": not problems, "problems": problems, "measure_calls": calls}


def cuts_from_layout(cfg0: dict, cfg1: dict) -> dict:
    """The pure structural cuts (no bias_add) that turn cfg0's layout into cfg1's."""
    L0, L1 = cfg0["layout"], cfg1["layout"]
    cuts: dict = {"drop_layers": {}, "kv": {}, "q": {}, "heads": {}, "mlp": {}}
    for p in (*N_SIZES, "mimi_tr"):
        kept = {e["orig"] for e in L1[p]}
        cuts["drop_layers"][p] = [e["orig"] for e in L0[p] if e["orig"] not in kept]
        for e in L1[p]:
            key = f"{p}.{e['orig']}"
            if p == "mimi_tr":
                cuts["heads"][key] = e["heads"]
            else:
                cuts["kv"][key], cuts["q"][key] = e["kv"], e["q"]
            cuts["mlp"][key] = e["mlp"]
    kept = {e["orig"] for e in L1["mog"]["trunk"]}
    cuts["drop_layers"]["mog.trunk"] = [e["orig"] for e in L0["mog"]["trunk"] if e["orig"] not in kept]
    for e in L1["mog"]["trunk"]:
        cuts["mlp"][f"mog.trunk.{e['orig']}"] = e["mlp"]
    cuts["mog_components"], cuts["mog_rank"] = L1["mog"]["components"], L1["mog"]["rank"]
    cuts["phone_rows"], cuts["lang_rows"] = L1["phone_rows"], L1["lang_rows"]
    cuts["drop_layers"] = {k: v for k, v in cuts["drop_layers"].items() if v}
    return cuts


_BIAS = [(re.compile(r"(phone_former|temp_former|dep_former)\.layers\.(\d+)\.mlp\.w2\.bias"), None),
         (re.compile(r"mimi\.decoder_transformer\.transformer\.layers\.(\d+)\.linear2\.bias"), "mimi_tr"),
         (re.compile(r"mog_head\.mlp\.(\d+)\.down_proj\.bias"), "mog.trunk")]


def _bias_part(key: str, lay: dict):
    """(part key with ORIGINAL index, kept units, width) for an MLP down-projection bias, else None."""
    for rx, part in _BIAS:
        m = rx.fullmatch(key)
        if not m:
            continue
        if part is None:
            p, pos = m.group(1), int(m.group(2))
            e = lay[p][pos]
        elif part == "mimi_tr":
            p, e = "mimi_tr", lay["mimi_tr"][int(m.group(1))]
        else:
            p, e = "mog.trunk", lay["mog"]["trunk"][int(m.group(1))]
        return f"{p}.{e['orig']}", e["mlp"]
    return None


def _close(got: torch.Tensor, want: np.ndarray) -> bool:
    w = torch.tensor(want, dtype=torch.float32).to(got.dtype).float().numpy()  # same rounding as the stored bias
    return bool(np.allclose(got.float().numpy(), w, atol=1e-3, rtol=1e-2))


def audit_outputs(state0, cfg0, state1, cfg1, stats) -> dict:
    """Compare every output tensor with the plain structural slice of the original. MLP down-projection
    biases may differ only by the mlp_mean compensation for that layer's removed units (fails otherwise);
    any other changed tensor is listed (hand-set values must be explained in NOTES.md)."""
    ref, _ = load.apply_cuts(state0, copy.deepcopy(cfg0), cuts_from_layout(cfg0, cfg1))
    lay1 = cfg1["layout"]
    problems, modified = [], []
    extra = set(state1) - set(ref)
    for k in sorted(set(ref) - set(state1)):
        problems.append(f"{k}: missing from the output")
    for k in sorted(set(state1)):
        b = state1[k]
        bp = _bias_part(k, lay1)
        if k in extra and bp is None:
            problems.append(f"{k}: tensor the structural cut does not have")
            continue
        a = ref.get(k)
        if a is not None and a.shape != b.shape:
            problems.append(f"{k}: shape {tuple(b.shape)} != {tuple(a.shape)}")
            continue
        if a is not None and torch.equal(a, b):
            continue
        if bp is not None:
            part, kept = bp
            width = len(stats[f"{part}.mlp.mean_act"]) if f"{part}.mlp.mean_act" in stats else None
            removed = sorted(set(range(width)) - set(kept)) if width else []
            comp = compensation(state0, stats, part, removed) if removed else np.zeros(b.shape[0])
            base = a.float().numpy() if a is not None else 0.0
            if not _close(b, base + comp):
                problems.append(f"{k}: bias change is not the mlp_mean compensation for its removed units")
            continue
        modified.append(k)
    return {"ok": not problems, "problems": problems, "modified_tensors": modified}


def _import_shrink(ws: Path):
    for name in [n for n in sys.modules if n == "tools" or n.startswith("tools.") or n == "cutlib"]:
        del sys.modules[name]
    spec = importlib.util.spec_from_file_location(f"shrink_{ws.name}_{time.time_ns()}", ws / "shrink.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ws))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ws))
    return mod


def _hash(state, cfg) -> str:
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode())
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run_shrink(ws: Path, fraction: float, full=None):
    """Run shrink twice on fresh copies; the two outputs must hash the same."""
    ws = Path(ws)
    state, cfg = full if full is not None else load.load_fixed_state(DATA / "fixed_state.safetensors",
                                                                     DATA / "fixed_layout.json")

    def once():
        mod = _import_shrink(ws)
        sys.path.insert(0, str(ws))
        try:
            return mod.shrink(dict(state), copy.deepcopy(cfg), fraction)
        finally:
            sys.path.remove(str(ws))

    s1, c1 = once()
    h1 = _hash(s1, c1)
    del s1, c1
    gc.collect()
    s2, c2 = once()
    if _hash(s2, c2) != h1:
        raise Nondeterministic(f"shrink({fraction}) gave two different results")
    return s2, c2


def edit_hash(ws: Path) -> str:
    h = hashlib.sha256()
    for p in sorted([*Path(ws).glob("*.py"), *Path(ws).glob("*.json")]):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def _harness_stats() -> dict:
    """The harness's own copy of the Farsi practice statistics, never the editor-writable workspace copy."""
    return dict(np.load(STATS / "practice_fa.npz"))


def _passes(r: dict, full: dict, target: int) -> dict:
    out = {"pass_cer": r["cer"] <= full["cer"] + BAR["cer"], "pass_spk": r["spk"] >= full["spk"] - BAR["spk"]}
    if target == 1:
        if full["en_rate"] < MIN_EN:
            out["pass_en"], out["en_rule_dropped"] = None, True
        else:
            out["pass_en"] = r["en_rate"] >= full["en_rate"] - BAR["en"]
    return out


def score(ws: Path, fractions=None, draws=(0,), full=None) -> dict:
    from tts_shrink import eval as ev

    ws = Path(ws)
    h = _harness(ws)
    target = h["target"]
    eh = edit_hash(ws)
    cache = ART / f"edit_{ws.name}.json"
    out = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if out.get("edit_hash") != eh or out.get("draws") != list(draws):
        out = {"ws": ws.name, "target": target, "edit_hash": eh, "draws": list(draws), "fractions": {}}
    if fractions is None:
        fractions = list(FRACTIONS) + list(getattr(_import_shrink(ws), "EXTRA_FRACTIONS", []))
    state, cfg = full if full is not None else load.load_fixed_state(DATA / "fixed_state.safetensors",
                                                                     DATA / "fixed_layout.json")
    n0 = load.count_params(state)
    stats = _harness_stats()
    sets = score_sets(target)
    full_r = {s: ev.evaluate("full", s, None, draws) for s in sets}
    full_num = {"cer": full_r["test_fa"]["cer"], "spk": full_r["test_fa"]["spk"]}
    full_num["en_rate"] = full_r["cs_test"]["en_rate"]
    out["full"] = full_num
    for f in fractions:
        key = str(f)
        if key in out["fractions"]:
            continue
        s1, c1 = run_shrink(ws, f, full=(state, cfg))
        a = audit_outputs(state, cfg, s1, c1, stats)
        n = load.count_params(s1)
        del s1, c1
        gc.collect()
        cuts = ("shrink", ws / "shrink.py", f)
        r = ev.evaluate(f"edit_{ws.name}", "test_fa", cuts, draws)
        rec = {"params": n, "fraction": n / n0, "within_target": n <= (f + 0.01) * n0,
               "cer": r["cer"], "spk": r["spk"], "per_item": r["per_item"], "spk_per_item": r["spk_per_item"],
               "rtf": r["rtf"], "first_audio_s": r["first_audio_s"], "peak_mem_mb": r["peak_mem_mb"],
               "n_capped": r["n_capped"], "audit": a}
        if "cs_test" in sets:
            cs = ev.evaluate(f"edit_{ws.name}", "cs_test", cuts, draws)
            rec.update(en_rate=cs["en_rate"], en_per_item=cs["per_item"], spk_cs=cs["spk"])
        rec.update(_passes(rec, full_num, target))
        rec["passes"] = bool(rec["within_target"] and a["ok"] and rec["pass_cer"] and rec["pass_spk"]
                             and rec.get("pass_en") is not False)
        out["fractions"][key] = rec
        ART.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    st = audit_static(ws)
    outs = [v["audit"] for v in out["fractions"].values()]
    out["audit"] = {"ok": st["ok"] and all(a["ok"] for a in outs), "static": st,
                    "output_problems": sorted({p for a in outs for p in a["problems"]}),
                    "modified_tensors": sorted({p for a in outs for p in a["modified_tensors"]})}
    for v in out["fractions"].values():
        v["passes"] = bool(v["passes"] and out["audit"]["ok"])
    ART.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))


if __name__ == "__main__":
    ws_dir = Path(sys.argv[1])
    fr = [float(x) for x in sys.argv[2:]] or None
    r = score(ws_dir, fractions=fr)
    for k, v in r["fractions"].items():
        print(k, f"params {v['params']:,} ({v['fraction']:.3f})", "within" if v["within_target"] else "OVER",
              f"CER {100 * v['cer']:.2f}%  spk {v['spk']:.3f}", f"en {v.get('en_rate')}", "PASS" if v["passes"] else "")
    print("audit ok:", r["audit"]["ok"], r["audit"]["output_problems"][:5], r["audit"]["static"]["problems"][:5])
