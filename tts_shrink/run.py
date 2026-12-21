"""[main env] Stage 0 and summary commands. Results accumulate in tts_shrink/artifacts/stage0.json.

python -m tts_shrink.run floor                 full model on Farsi test, draws 0,1,2 → how many draws the study uses
python -m tts_shrink.run full                  full model on Farsi practice and test with the chosen draws
python -m tts_shrink.run pilot                 full model on English-in-Farsi (needs Amirali's check), draws 0,1,2
python -m tts_shrink.run baselines <target> [method…]   training-free baselines at every fraction
python -m tts_shrink.run kokoro                Fable-edited Kokoro reference on the Farsi test sentences"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from tts_shrink.paths import ART, DATA, OUT

S0 = ART / "stage0.json"
FRACTIONS = (0.75, 0.50, 0.33, 0.25)
METHODS = ("magnitude", "activity", "layer_importance")
CUTS = OUT / "baseline_cuts"


def _load() -> dict:
    return json.loads(S0.read_text(encoding="utf-8")) if S0.exists() else {}


def _save(d: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    S0.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def _brief(r: dict) -> dict:
    keep = ("cer", "cer_per_draw", "spk", "spk_per_draw", "en_rate", "en_rate_per_draw", "params", "rtf",
            "first_audio_s", "peak_mem_mb", "n_capped", "file_mb")
    return {k: r[k] for k in keep if k in r}


def draws() -> tuple:
    d = _load()
    if "floor" not in d:
        raise SystemExit("run floor first")
    return tuple(d["floor"]["draws"])


def floor_decision(per_draw: dict[str, list[float]]) -> dict:
    """Two draws if the largest gap between draws on any measure exceeds half that measure's bar."""
    half = {"cer": 0.005, "spk": 0.025, "en_rate": 0.05}
    gaps = {m: max(v) - min(v) for m, v in per_draw.items()}
    two = any(gaps[m] > half[m] for m in gaps)
    return {"gaps": gaps, "half_bars": {m: half[m] for m in gaps}, "two_draws": two}


def cmd_floor():
    from tts_shrink import eval as ev
    rs = [ev.evaluate("full", "test_fa", None, [k]) for k in (0, 1, 2)]
    dec = floor_decision({"cer": [r["cer"] for r in rs], "spk": [r["spk"] for r in rs]})
    d = _load()
    d["floor"] = {"per_draw": [_brief(r) for r in rs], **dec, "draws": [0, 1] if dec["two_draws"] else [0]}
    _save(d)
    print(json.dumps(d["floor"], indent=1))


def cmd_full():
    from tts_shrink import eval as ev
    dr = draws()
    d = _load()
    d["full"] = {s: _brief(ev.evaluate("full", s, None, dr)) for s in ("practice_fa", "test_fa")}
    _save(d)
    print(json.dumps(d["full"], indent=1))
    if d["full"]["test_fa"]["cer"] > 0.10:
        raise SystemExit("full-model test CER above 10%: stop and check the scorer")


def cmd_pilot():
    from tts_shrink import eval as ev
    rs = [ev.evaluate("full", "cs_test", None, [k]) for k in (0, 1, 2)]
    dec = floor_decision({"en_rate": [r["en_rate"] for r in rs], "spk": [r["spk"] for r in rs]})
    d = _load()
    full_en = float(np.mean([r["en_rate"] for r in rs[:len(draws())]]))
    d["pilot"] = {"per_draw": [_brief(r) for r in rs], **dec, "en_rate": full_en,
                  "en_rule_applies": full_en >= 0.60}
    if dec["two_draws"] and d["floor"]["draws"] == [0]:
        d["floor"]["draws"] = [0, 1]
        d["floor"]["two_draws_from"] = "pilot"
    _save(d)
    print(json.dumps(d["pilot"], indent=1))


def _stats(target: int) -> list[dict]:
    from tts_shrink.activity import STATS
    names = ["practice_fa"] + (["cs_practice"] if target == 1 else [])
    return [dict(np.load(STATS / f"{n}.npz")) for n in names]


def _write_cuts(name: str, cuts: dict) -> Path:
    CUTS.mkdir(parents=True, exist_ok=True)
    p = CUTS / f"{name}.json"
    p.write_text(json.dumps(cuts), encoding="utf-8")
    return p


def _harm(target: int):
    """Practice harm for layer_importance: Farsi CER, plus (Target 1) the share of English words lost."""
    from tts_shrink import eval as ev

    def measure(cuts: dict) -> float:
        p = _write_cuts(f"li_t{target}_probe_{abs(hash(json.dumps(cuts, sort_keys=True)))}", cuts)
        h = ev.evaluate(f"li_t{target}", "practice_fa", p)["cer"]
        if target == 1:
            h += 1 - ev.evaluate(f"li_t{target}", "cs_practice", p)["en_rate"]
        return h
    return measure


def cmd_baselines(target: int, methods=METHODS):
    from tts_shrink import eval as ev, load
    from tts_shrink.baselines import prune

    state, config = load.load_fixed_state(DATA / "fixed_state.safetensors", DATA / "fixed_layout.json")
    stats = _stats(target)
    dr = draws()
    sets = ["test_fa"] + (["cs_test"] if target == 1 else [])
    d = _load()
    key = f"baselines_t{target}"
    d.setdefault(key, {})
    fr = list(FRACTIONS) + list(d.get("extra_fractions", []))
    jobs = [(m, f) for m in methods if m != "palette_trim" for f in fr]
    if "palette_trim" in methods:
        jobs.append(("palette_trim", None))
    for m, f in jobs:
        name = f"t{target}_{m}" + (f"_{f}" if f is not None else "")
        if name in d[key]:
            continue
        cache = CUTS / f"li_order_t{target}.json" if m == "layer_importance" else None
        cuts = prune.cuts_for(m, f or 1.0, stats, state, config, measure=_harm(target) if cache else None, cache=cache)
        p = _write_cuts(name, cuts)
        n = load.count_params(load.apply_cuts(state, config, cuts)[0])
        rec = {"method": m, "fraction_target": f, "params": n, "fraction": n / load.count_params(state),
               "within_target": f is None or n <= (f + 0.01) * load.count_params(state)}
        for s in sets:
            rec[s] = _brief(ev.evaluate(f"base_{name}", s, p, dr))
        d = _load()
        d.setdefault(key, {})[name] = rec
        _save(d)
        print(name, json.dumps({s: {k: rec[s].get(k) for k in ("cer", "spk", "en_rate")} for s in sets}), flush=True)


def cmd_kokoro():
    from tts_shrink.baselines import kokoro
    r = kokoro.score_test()
    d = _load()
    d["kokoro"] = {k: r[k] for k in ("cer", "n", "params")}
    _save(d)
    print(d["kokoro"])


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    cmd = a[0]
    if cmd == "floor":
        cmd_floor()
    elif cmd == "full":
        cmd_full()
    elif cmd == "pilot":
        cmd_pilot()
    elif cmd == "baselines":
        cmd_baselines(int(a[1]), tuple(a[2:]) or (*METHODS, "palette_trim"))
    elif cmd == "kokoro":
        cmd_kokoro()
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
