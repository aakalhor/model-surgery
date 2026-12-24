"""[main env] evaluate(): venv generation → venv speaker similarity → recognizer scores; cached per draw."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from tts_shrink import score
from tts_shrink.paths import DATA, OUT, REPO, VENV_PY

SCORES = OUT / "scores"
CLIPS = DATA / "clips"
CAP_MAX, CAP_X = 40.0, 3.0
BYTES_PER_PARAM = 2  # bf16 on the GPU


def _sents(name: str):
    from tts_shrink import sentences as S
    if name.startswith("contrast_"):
        return S.contrast()[name[len("contrast_"):]]
    return {"test_fa": S.test_fa, "practice_fa": S.practice_fa, "cs_test": S.cs_test, "cs_practice": S.cs_practice}[name]()


def caps_from(manifest: list[dict]) -> dict[str, float]:
    return {r["id"]: min(CAP_X * r["audio_s"], CAP_MAX) for r in manifest}


def cuts_hash(cuts) -> str:
    """cuts: None, a cuts.json path, or ("shrink", shrink.py path, fraction). A shrink.py is keyed by every
    .py and .json file in its folder (what it may import or read) and the fraction."""
    if cuts is None:
        return "none"
    if isinstance(cuts, tuple):
        _, py, frac = cuts
        h = hashlib.sha256(f"{frac:.6f}".encode())
        for p in sorted([*Path(py).parent.glob("*.py"), *Path(py).parent.glob("*.json")]):
            h.update(p.name.encode() + p.read_bytes())
        return "s" + h.hexdigest()[:11]
    return hashlib.sha256(Path(cuts).read_bytes()).hexdigest()[:12]


def _run(args: list[str]) -> None:
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8")
    subprocess.run([str(VENV_PY), *args], cwd=REPO, env=env, check=True)


def _gen(system, set_name, cuts, draw, out_dir: Path, cap_file) -> None:
    args = ["-m", "tts_shrink.vox", "gen", "--system", system, "--set", set_name, "--draw", str(draw), "--out", str(out_dir)]
    if isinstance(cuts, tuple):
        args += ["--shrink", str(cuts[1]), "--fraction", str(cuts[2])]
    elif cuts is not None:
        args += ["--cuts", str(cuts)]
    if cap_file is not None:
        args += ["--cap", str(cap_file)]
    _run(args)


def _spk(out_dir: Path) -> None:
    _run(["-m", "tts_shrink.spk", str(out_dir)])


def _cap_file(set_name: str, draw: int, required: bool = False) -> Path | None:
    full = SCORES / f"full__{set_name}__none__d{draw}.json"
    if not full.exists():
        if required:
            raise RuntimeError(f"score the full model on {set_name} draw {draw} first: a cut model's length cap "
                               "comes from the full model's durations")
        return None
    caps = caps_from([{"id": k, "audio_s": v} for k, v in json.loads(full.read_text(encoding="utf-8"))["durations"].items()])
    f = OUT / "caps" / f"{set_name}__d{draw}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(caps), encoding="utf-8")
    return f


def _one(system, set_name, cuts, draw, keep) -> dict:
    f = SCORES / f"{system}__{set_name}__{cuts_hash(cuts)}__d{draw}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    sents = _sents(set_name)
    out = CLIPS / system / set_name / cuts_hash(cuts) / f"d{draw}"
    cap = None if system == "full" else _cap_file(set_name, draw, required=True)
    _gen(system, set_name, cuts, draw, out, cap)
    _spk(out)
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    info = json.loads((out / "system.json").read_text(encoding="utf-8"))
    spk = json.loads((out / "spk.json").read_text(encoding="utf-8"))
    rec = {"system": system, "set": set_name, "draw": draw, "cuts": cuts_hash(cuts),
           "spk_per_item": {s["id"]: spk[s["id"]] for s in sents},
           "durations": {r["id"]: r["audio_s"] for r in man},
           "gen_s": sum(r["gen_s"] for r in man), "audio_s": sum(r["audio_s"] for r in man),
           "first_audio_s": [r["first_audio_s"] for r in man if r["first_audio_s"] is not None],
           "n_capped": sum(r["stopped_by_cap"] for r in man), **info}
    if set_name.startswith("cs_"):
        rec["en"] = score.english_hits(out, sents)
    else:
        rec["fa"] = score.farsi_cer(out, sents)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return json.loads(f.read_text(encoding="utf-8"))


def evaluate(system: str, set_name: str, cuts=None, draws=(0,), keep: bool = False) -> dict:
    recs = [_one(system, set_name, cuts, d, keep) for d in draws]
    mean = lambda xs: sum(xs) / len(xs)
    spk = [mean(list(r["spk_per_item"].values())) for r in recs]
    firsts = [x for r in recs for x in r["first_audio_s"]]
    out = {"system": system, "set": set_name, "draws": list(draws),
           "spk": mean(spk), "spk_per_draw": spk,
           "per_item": {r["draw"]: (r.get("fa") or r.get("en"))["per_item"] for r in recs},
           "hyp": {r["draw"]: (r.get("fa") or r.get("en"))["hyp"] for r in recs},
           "spk_per_item": {r["draw"]: r["spk_per_item"] for r in recs},
           "rtf": sum(r["gen_s"] for r in recs) / max(sum(r["audio_s"] for r in recs), 1e-9),
           "first_audio_s": mean(firsts) if firsts else None,
           "peak_mem_mb": max(r["peak_mem_mb"] for r in recs), "params": recs[0]["params"],
           "file_mb": round(recs[0]["params"] * BYTES_PER_PARAM / 2**20, 1),
           "n_capped": sum(r["n_capped"] for r in recs)}
    if "fa" in recs[0]:
        out["cer"] = mean([r["fa"]["cer"] for r in recs])
        out["cer_per_draw"] = [r["fa"]["cer"] for r in recs]
    if "en" in recs[0]:
        out["en_rate"] = mean([r["en"]["rate"] for r in recs])
        out["en_rate_per_draw"] = [r["en"]["rate"] for r in recs]
    return out
