"""Stage 0: python -m whisper_shrink.run {fetch | full | baselines [fractions...] | external}
Results accumulate in whisper_shrink/artifacts/stage0.json; every step resumes from cached chunks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "stage0.json"
FRACTIONS = (0.75, 0.50, 0.33, 0.25)


def _load() -> dict:
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}


def _save(d: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def _score(sw, items, name, n, n0, f=None) -> dict:
    from whisper_shrink import eval as ev

    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    r = ev.score_set(sw, items, name)
    e = {"params": n, "fraction": n / n0, "cer": r["cer"], "wer": r["wer"], "per_item": r["per_item"],
         "sec_per_clip": (time.time() - t) / len(items), "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
    if f is not None:
        e["target"] = f
        e["within_target"] = n <= (f + 0.01) * n0
    return e


def cmd_fetch():
    from whisper_shrink import data, fetch

    fetch.fetch_model()
    for s in ("dev", "test"):
        fetch.fetch_fleurs("fa_ir", s)
    data.fetch_contrast()


def cmd_full():
    from whisper_shrink import data, load

    d = _load()
    state, cfg = load.load_full()
    n0 = load.count_params(state)
    sw = load.load_shrunk(state, cfg)
    d["n_full"] = n0
    d["full"] = {"test": _score(sw, data.test_items(), "full_test", n0, n0),
                 "practice": _score(sw, data.practice_items(), "full_practice", n0, n0)}
    _save(d)
    c = d["full"]["test"]["cer"]
    print(f"full model: params {n0:,}  test CER {100 * c:.2f}%  practice CER {100 * d['full']['practice']['cer']:.2f}%")
    if c > 0.30:
        print("STOP: test CER > 30%; the bar is meaningless")


def cmd_baselines(fractions):
    from whisper_shrink import activity, data, load
    from whisper_shrink.baselines import prune

    d = _load()
    d.setdefault("baselines", {})
    state, cfg = load.load_full()
    n0 = load.count_params(state)
    stats = activity.collect(data.practice_items(), "fa_practice")
    jobs = [(m, f) for m in ("magnitude", "activity", "layer_importance", "activity_comp") for f in fractions] + [("vocab_trim", 1.0)]
    for m, f in jobs:
        key = f"{m}@{f}"
        if key in d["baselines"]:
            continue
        t = time.time()
        cuts = prune.cuts_for(m, f, stats, state=state, cfg=cfg)
        s2, c2 = load.apply_cuts(state, cfg, cuts)
        n = load.count_params(s2)
        sw = load.load_shrunk(s2, c2)
        d["baselines"][key] = _score(sw, data.test_items(), f"base_{m}_{f}", n, n0, None if m == "vocab_trim" else f)
        d["baselines"][key]["method"] = m
        _save(d)
        print(f"{key}: params {n:,} ({n / n0:.3f})  test CER {100 * d['baselines'][key]['cer']:.2f}%  "
              f"{time.time() - t:.0f}s", flush=True)
        del sw, s2, c2
        torch.cuda.empty_cache()


def cmd_external():
    from huggingface_hub import HfApi

    from whisper_shrink.baselines import external

    d = _load()
    d.setdefault("external", {})
    n0 = d["n_full"]
    for mid in external.MODELS:
        if mid in d["external"]:
            continue
        rev = HfApi().model_info(mid).sha
        r = external.score(mid, rev)
        d["external"][mid] = {"revision": rev, "params": r["params"], "fraction": r["params"] / n0,
                              "cer": r["cer"], "wer": r["wer"], "per_item": r["per_item"]}
        _save(d)
        print(f"{mid}@{rev[:8]}: params {r['params']:,}  test CER {100 * r['cer']:.2f}%", flush=True)


def cmd_summary():
    from tts.eval.asr import _norm_fa
    from whisper_shrink import data, summary

    d = _load()
    edits = {}
    for r in ("a", "b", "c"):
        f = OUT.parent / f"edit_{r}.json"
        if f.exists():
            edits[r] = json.loads(f.read_text(encoding="utf-8"))
    lens = {x["id"]: max(1, len(_norm_fa(x["text"]))) for x in data.test_items()}
    s = summary.build(d, edits, lens)
    (OUT.parent / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    summary.curve(s, OUT.parent / "curve.png")
    print(json.dumps({r: v["headline"] for r, v in s["runs"].items()}), {f: (v["n_pass"], round(v["mean_cer"], 4))
                                                                          for f, v in s["per_fraction"].items()})


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fetch":
        cmd_fetch()
    elif c == "full":
        if "--set" in sys.argv:
            cv = HERE.parent / "data" / "whisper_shrink" / "cv_fa"
            print("Common Voice folder missing; skipped" if not cv.exists() else "cv scoring not implemented")
        else:
            cmd_full()
    elif c == "baselines":
        cmd_baselines([float(x) for x in sys.argv[2:]] or list(FRACTIONS))
    elif c == "external":
        cmd_external()
    elif c == "summary":
        cmd_summary()
    else:
        raise SystemExit(__doc__)
