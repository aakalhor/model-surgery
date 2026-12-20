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

from tts.baselines.common import protected_symbols
from tts.kokoro_io import UnknownSymbolError, build_from_state, load_base, n_rows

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


def _english_audio_identical(base, edited) -> bool:
    """English synthesis with punctuation the retention set lacks must be bit-identical after the edit."""
    from tts.inventory import PUNCT_SENTENCES, retention_sentences
    from tts.kokoro_io import english_ipa, synth, tokens_from_ipa

    for sent in (*PUNCT_SENTENCES, *retention_sentences()[:2]):
        toks = tokens_from_ipa(base, english_ipa(sent))
        if not np.array_equal(synth(base, toks).audio, synth(edited, toks).audio):
            return False
    return True


def _asr_calls(ws: Path) -> int | None:
    """Recognizer calls, read from the harness's own log (never from a path stored in the workspace)."""
    import tts.make_ws as mw

    run = ws.name.split("editor_ws_s1_", 1)[-1]
    log = mw.CALL_LOGS / f"{run}.jsonl"
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else None


def tools_intact(ws: Path) -> bool:
    """Every tool the editor was given is byte-identical to the template (the editor could edit them)."""
    tpl = Path(__file__).resolve().parent / "ws_template" / "tools"
    for f in tpl.rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts:
            g = ws / "tools" / f.relative_to(tpl)
            if not g.exists() or g.read_bytes() != f.read_bytes():
                return False
    return True


def score_edit(ws: Path, do_eval: bool = True, base=None, parts=None) -> dict:
    """Audit + evaluation. Results are cached per part in ART/edit_results_<ws>.json, so a run that is
    stopped can resume: pass `parts` to run only some of PARTS (each part is one evaluate() call)."""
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
    used_idx = sorted(base.vocab[s] for s in protected_symbols() if s in base.vocab)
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
    edited = build_from_state(base, state, vocab)
    result = {
        "ws": ws.name, "audit": audit, "deterministic": deterministic,
        "english_rows_changed": len(eng_changed), "other_params_changed": other, "new_rows": new_rows,
        "asr_calls": _asr_calls(ws),
        "tools_intact": tools_intact(ws),
        "english_audio_identical": _english_audio_identical(base, edited),
    }
    if not do_eval:
        return result

    import tts.eval.run_eval as rv
    from tts.baselines.closed_form import closed_form_system
    from tts.baselines.common import make_map
    from tts.baselines.naive import NAIVE_FALLBACK
    from tts.eval.asr import release_models
    from tts.system import System

    out = ART / f"edit_results_{ws.name}.json"
    cache = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    edit_sha = hashlib.sha256((ws / "edit.py").read_bytes()).hexdigest()
    if cache.get("edit_sha256") != edit_sha:
        cache = {"edit_sha256": edit_sha}
    fable = System(ws.name, build_from_state(base, state, vocab), pmap)
    cf = None
    for part in (parts or PARTS):
        if part in cache.get("parts", {}):
            continue
        if part == "whisper":
            r = rv.evaluate(fable, "whisper", out_dir=Path("tts/out") / ws.name)
        elif part == "ctc":
            r = rv.evaluate(fable, "ctc")
        elif part == "map_only":
            try:
                r = rv.evaluate(System("map_only", base, pmap))
            except UnknownSymbolError as e:
                r = {"cer_test": f"n/a: editor map needs rows the base model lacks ({e})"}
        else:
            cf = cf or closed_form_system(base)
            if part == "grid_g1":
                r = rv.evaluate(System("g1", cf.base, make_map(cf.base, NAIVE_FALLBACK)))
            elif part == "grid_g2":
                r = rv.evaluate(System("g2", fable.base, make_map(fable.base, NAIVE_FALLBACK)))
            else:
                try:
                    r = rv.evaluate(System("g3", cf.base, pmap))
                except UnknownSymbolError as e:
                    r = {"cer_test": f"n/a: editor map uses rows the closed-form model lacks ({e})"}
        cache.setdefault("parts", {})[part] = r
        release_models()
        out.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    got = cache.get("parts", {})
    if "whisper" in got:
        result["eval"] = got["whisper"]
    if "ctc" in got:
        result["eval_ctc"] = got["ctc"]
    if "map_only" in got and "whisper" in got:
        result["map_vs_rows"] = {"full_edit": got["whisper"]["cer_test"],
                                 "map_only_editor_rows_removed": got["map_only"]["cer_test"]}
    cache.update(result)
    out.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = score_edit(Path(sys.argv[1]), parts=sys.argv[2:] or None)
    print(json.dumps({k: v for k, v in r.items() if k not in ("eval", "eval_ctc")}, ensure_ascii=False, indent=1))
    for k in ("eval", "eval_ctc"):
        if k in r:
            print(k, "CER", r[k]["cer_test"], "pairs", r[k]["pairs_acc"], "en_ok", r[k]["en_ok"])
