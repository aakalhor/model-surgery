"""Build an editor workspace: whisper_shrink/editor_ws_<run>/ (model and stats are gitignored)."""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import numpy as np

from whisper_shrink import activity, data, load

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TEMPLATE = HERE / "ws_template"
CALLS = HERE / "out" / "calls"
BUDGET = 60
SMALL = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
         "merges.txt", "normalizer.json", "added_tokens.json", "special_tokens_map.json", "preprocessor_config.json")


def _full_practice_cer() -> float:
    from whisper_shrink import eval as ev, run

    if run.OUT.exists():                      # Stage 0 already measured it: don't load 3 GB onto a busy GPU
        d = json.loads(run.OUT.read_text(encoding="utf-8"))
        if "full" in d:
            return d["full"]["practice"]["cer"]

    return ev.score_set(load.load_shrunk(*load.load_full()), data.practice_items(), "full_practice")["cer"]


def make_ws(run: str) -> Path:
    ws = HERE / f"editor_ws_{run}"
    if ws.exists():
        raise FileExistsError(f"{ws} exists; remove it first if you really mean to rebuild run {run!r}")
    shutil.copytree(TEMPLATE, ws, ignore=shutil.ignore_patterns("__pycache__"))
    m = ws / "model"
    m.mkdir()
    os.link(load.MODEL_DIR / "model.safetensors", m / "model.safetensors")
    for f in SMALL:
        if (load.MODEL_DIR / f).exists():
            shutil.copy(load.MODEL_DIR / f, m / f)
            os.chmod(m / f, stat.S_IREAD)
    os.chmod(m / "model.safetensors", stat.S_IREAD)
    (ws / "stats").mkdir()
    np.savez(ws / "stats" / "fa_practice.npz", **activity.collect(data.practice_items(), "fa_practice"))
    for lang, items in data.contrast_items().items():
        np.savez(ws / "stats" / f"contrast_{lang}.npz", **activity.collect(items, f"contrast_{lang}"))
    t = (ws / "TASK.md").read_text(encoding="utf-8").replace("{FULL_CER}", f"{100 * _full_practice_cer():.1f}")
    (ws / "TASK.md").write_text(t, encoding="utf-8")
    CALLS.mkdir(parents=True, exist_ok=True)
    log = CALLS / f"{run}.jsonl"
    log.write_text("", encoding="utf-8")
    (ws / "tools" / "_harness.json").write_text(json.dumps(
        {"repo": str(REPO), "run": run, "call_log": str(log), "budget": BUDGET}), encoding="utf-8")
    return ws


def remove_ws(run: str) -> None:
    ws = HERE / f"editor_ws_{run}"
    for p in ws.rglob("*"):
        if p.is_file():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(ws)


if __name__ == "__main__":
    import sys

    print(make_ws(sys.argv[1]))
