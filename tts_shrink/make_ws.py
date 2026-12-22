"""[main env] Build an editor workspace tts_shrink/editor_ws_t<target><run>/ (model/ and stats/ are gitignored).

Target 1: Farsi with English words inside Farsi sentences. Target 2: pure Farsi (gets Target 1's NOTES in prior/).
The workspace holds no audio, no sentence texts, no recognizer and no voice file."""
from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

from tts_shrink.paths import DATA, OUT, REPO

HERE = Path(__file__).resolve().parent
WS_ROOT = HERE
TEMPLATE = HERE / "ws_template"
FIXED = DATA / "fixed_state.safetensors"
LAYOUT = DATA / "fixed_layout.json"
STATS = DATA / "stats"
CALLS = OUT / "calls"
BUDGET = 60
CONTRAST = ("contrast_en_us", "contrast_tr_tr", "contrast_hi_in")

TARGET = {
    1: dict(title="a Farsi speech generator that still says English words inside Farsi sentences",
            block=("The small model must speak **Farsi**, and keep saying the **English words** Farsi speakers mix "
                   "into their sentences (\"the meeting is about machine learning\" with the English words in Latin "
                   "letters inside Farsi text). It may lose every other language, and it only ever speaks in one "
                   "fixed female voice."),
            practice=("the 40 Farsi practice sentences and 20 practice sentences that mix English words into Farsi"),
            en_line=("- English words kept: on the English-in-Farsi sentences, a multilingual recognizer finds "
                     "**{en:.0f}%** of the English words in the full model's audio. The small model may fall at most "
                     "**10 points** below the full model's own rate on the unseen test sentences.\n"),
            prior=""),
    2: dict(title="a pure Farsi speech generator",
            block=("The small model must speak **pure Farsi** in one fixed female voice. It may lose every other "
                   "language, English included (English words would just be read with Farsi sounds)."),
            practice="the 40 Farsi practice sentences",
            en_line="",
            prior=("\n## Earlier runs\n\n`prior/` holds the NOTES.md of three earlier runs that shrank this same model "
                   "while keeping English words inside Farsi sentences. Use what helps; this run's goal is pure Farsi, "
                   "so English-specific parts are now yours to remove.\n")),
}


def _full_numbers(target: int) -> dict:
    from tts_shrink import eval as ev
    fa = ev.evaluate("full", "practice_fa")
    out = {"cer": fa["cer"], "spk": fa["spk"]}
    if target == 1:
        out["en_rate"] = ev.evaluate("full", "cs_practice")["en_rate"]
    return out


def _fill(text: str, target: int, nums: dict) -> str:
    t = TARGET[target]
    rep = {"{TITLE}": t["title"], "{TARGET_BLOCK}": t["block"], "{PRACTICE}": t["practice"],
           "{FULL_CER}": f"{100 * nums['cer']:.1f}%", "{FULL_SPK}": f"{nums['spk']:.3f}",
           "{EN_LINE}": t["en_line"].format(en=100 * nums.get("en_rate", 0.0)), "{PRIOR}": t["prior"],
           "{CS_STATS}": " and 20 sentences with English words inside Farsi (`cs_practice.npz`)" if target == 1 else ""}
    for k, v in rep.items():
        text = text.replace(k, v)
    return text


def make_ws(run: str, target: int, prior: bool = True) -> Path:
    if target not in TARGET:
        raise ValueError(f"target must be 1 or 2, not {target!r}")
    ws = WS_ROOT / f"editor_ws_t{target}{run}"
    if ws.exists():
        raise FileExistsError(f"{ws} exists; remove it first if you really mean to rebuild it")
    stats = [STATS / f"{n}.npz" for n in ("practice_fa", *CONTRAST)]
    if target == 1:
        stats.append(STATS / "cs_practice.npz")
    use_prior = prior and target == 2
    prior = [WS_ROOT / f"editor_ws_t1{r}" / "NOTES.md" for r in "abc"] if use_prior else []
    for p in [FIXED, LAYOUT, *stats, *prior]:
        if not p.exists():
            raise FileNotFoundError(p)
    nums = _full_numbers(target)

    shutil.copytree(TEMPLATE, ws, ignore=shutil.ignore_patterns("__pycache__"))
    (ws / "model").mkdir()
    os.link(FIXED, ws / "model" / "fixed_state.safetensors")
    shutil.copy(LAYOUT, ws / "model" / "layout.json")
    for f in (ws / "model").iterdir():
        os.chmod(f, stat.S_IREAD)
    (ws / "stats").mkdir()
    for p in stats:
        shutil.copy(p, ws / "stats" / p.name)
    if prior:
        (ws / "prior").mkdir()
        for p in prior:
            shutil.copy(p, ws / "prior" / f"{p.parent.name.removeprefix('editor_ws_')}_NOTES.md")
    task = ws / "TASK.md"
    text = task.read_text(encoding="utf-8")
    if not use_prior:
        text = text.replace("{PRIOR}", "")
    task.write_text(_fill(text, target, nums), encoding="utf-8")
    CALLS.mkdir(parents=True, exist_ok=True)
    log = CALLS / f"{ws.name}.jsonl"
    log.write_text("", encoding="utf-8")
    (ws / "tools" / "_harness.json").write_text(json.dumps(
        {"repo": str(REPO), "ws": ws.name, "run": run, "target": target, "call_log": str(log), "budget": BUDGET}),
        encoding="utf-8")
    return ws


def remove_ws(ws: Path) -> None:
    for p in Path(ws).rglob("*"):
        if p.is_file():
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    shutil.rmtree(ws)


if __name__ == "__main__":
    import sys
    print(make_ws(sys.argv[1], int(sys.argv[2]), prior="--no-prior" not in sys.argv))
