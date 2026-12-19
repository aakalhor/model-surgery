"""Score an editor workspace's edit.py: audits, determinism, English rows, recognizer budget, evaluation,
and the 2x2 grid {naive map, editor map} x {closed-form weights, editor weights}.

edit.py is loaded in-process from its file path (no sys.path change, so sibling modules in the
workspace cannot shadow libraries) and run twice on fresh copies to check determinism.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

from tts.baselines.common import used_symbols
from tts.kokoro_io import UnknownSymbolError, load_base, n_rows

ART = Path(__file__).resolve().parent / "artifacts"
AUDIT = re.compile(r"optim|backward|\.grad\b|lstsq|pinv|soundfile|librosa|wave\.open|torchaudio|"
                   r"np\.load\(|scipy\.io|\.wav\b|sklearn|minimize\(")


def _load_edit(path: Path):
    spec = importlib.util.spec_from_file_location(f"edit_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.edit


def _digest(state: dict, vocab: dict, outs: list) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(np.ascontiguousarray(state[k]).tobytes())
    h.update(json.dumps(vocab, sort_keys=True, ensure_ascii=False).encode())
    h.update(json.dumps(outs).encode())
    return h.hexdigest()


def _probe_inputs() -> list[list[str]]:
    from tts.data_mana import split_items
    from tts.inventory import PERSIAN_PHONEMES

    return [list(PERSIAN_PHONEMES) + [" ", ".", ",", "?", "!"]] + [it["ipa"] for it in split_items("dev")]


def _asr_calls(ws: Path) -> int | None:
    h = ws / "tools" / "_harness.json"
    if not h.exists():
        return None
    log = Path(json.loads(h.read_text(encoding="utf-8"))["external_log"])
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


def score_edit(ws: Path, do_eval: bool = True, base=None) -> dict:
    ws = Path(ws)
    src = (ws / "edit.py").read_text(encoding="utf-8")
    audit = [f"line {src[:m.start()].count(chr(10)) + 1}: {m.group(0)}" for m in AUDIT.finditer(src)]
    base = base or load_base()
    edit = _load_edit(ws / "edit.py")
    probes = _probe_inputs()
    runs = []
    for _ in range(2):
        state, vocab, pmap = edit(base.model_state(), dict(base.vocab))
        outs = [[int(t) for t in pmap(p)] for p in probes]
        runs.append((state, vocab, pmap, _digest(state, vocab, outs)))
    state, vocab, pmap, _ = runs[0]
    deterministic = runs[0][3] == runs[1][3]

    orig = base.model_state()
    used_idx = sorted(base.vocab[s] for s in used_symbols())
    eng_changed = set()
    other = 0
    for k, v in orig.items():
        new = state[k]
        if k in base.table_names:
            for i in used_idx:
                if not np.array_equal(v[i], new[i]):
                    eng_changed.add(i)
        elif new.shape != v.shape or not np.array_equal(v, new):
            other += 1
    new_rows = n_rows(vocab) - n_rows(base.vocab)
    result = {
        "ws": ws.name, "audit": audit, "deterministic": deterministic,
        "english_rows_changed": len(eng_changed), "other_params_changed": other, "new_rows": new_rows,
        "asr_calls": _asr_calls(ws),
    }
    if not do_eval:
        return result

    from tts.baselines.closed_form import closed_form_system
    from tts.baselines.common import make_map
    from tts.baselines.naive import NAIVE_FALLBACK
    from tts.eval.run_eval import evaluate
    from tts.kokoro_io import build_from_state
    from tts.system import System

    fable = System(ws.name, build_from_state(base, state, vocab), pmap)
    result["eval"] = evaluate(fable, "whisper", out_dir=Path("tts/out") / ws.name)
    result["eval_ctc"] = evaluate(fable, "ctc")
    cf = closed_form_system(base)
    grid = {"naive_map|closed_form_weights": evaluate(System("g1", cf.base, make_map(cf.base, NAIVE_FALLBACK)))["cer_test"],
            "naive_map|editor_weights": evaluate(System("g2", fable.base, make_map(fable.base, NAIVE_FALLBACK)))["cer_test"],
            "editor_map|editor_weights": result["eval"]["cer_test"]}
    try:
        grid["editor_map|closed_form_weights"] = evaluate(System("g3", cf.base, pmap))["cer_test"]
    except UnknownSymbolError as e:
        grid["editor_map|closed_form_weights"] = f"n/a: editor map uses rows the closed-form model lacks ({e})"
    result["grid_2x2"] = grid
    out = ART / f"edit_results_{ws.name}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = score_edit(Path(sys.argv[1]))
    print(json.dumps({k: v for k, v in r.items() if k not in ("eval", "eval_ctc")}, ensure_ascii=False, indent=1))
    print("CER whisper", r["eval"]["cer_test"], "pairs", r["eval"]["pairs_acc"], "en_ok", r["eval"]["en_ok"])
