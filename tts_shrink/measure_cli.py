"""[main env] Harness side of tools/measure.py: the ONLY path that runs a modified model.
Capped at the workspace's budget; every call is appended to a log outside the workspace."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

N_FIXED = 500_036_130
N_SAMPLES = 8


def _harness(ws: Path) -> dict:
    """The workspace's _harness.json, with budget and call log taken from the harness side (the editor can
    write to its own folder, so the file's copies of those two are not trusted)."""
    from tts_shrink import make_ws
    h = json.loads((ws / "tools" / "_harness.json").read_text(encoding="utf-8"))
    h.update(budget=make_ws.BUDGET, call_log=str(make_ws.CALLS / f"{ws.name}.jsonl"))
    return h


def count_calls(log: Path) -> int:
    """Measure calls used: one 'attempt' line is written before each call; result lines don't count.
    Lines with neither key come from logs written before attempts were logged, one line per call."""
    if not Path(log).exists():
        return 0
    rows = [json.loads(l) for l in Path(log).read_text(encoding="utf-8").splitlines() if l.strip()]
    return sum(1 for r in rows if not r.get("result"))


def _measure(ws: Path, target: str, frac: float | None, h: dict) -> dict:
    from tts_shrink import eval as ev, sentences as S

    p = Path(target).resolve()
    if p.suffix == ".json":
        cuts = p
    elif p.suffix == ".py":
        if frac is None:
            raise SystemExit("give a fraction: python tools/measure.py shrink.py 0.5")
        cuts = ("shrink", p, frac)
    else:
        raise SystemExit("measure a cuts .json file or shrink.py with a fraction")
    system = f"measure_{h['ws']}"
    fa = ev.evaluate(system, "practice_fa", cuts)
    hyp = fa["hyp"][0]
    sents = S.practice_fa()
    out = {"cer": fa["cer"], "spk": fa["spk"], "params": fa["params"], "fraction": fa["params"] / N_FIXED,
           "n_capped": fa["n_capped"], "hash": ev.cuts_hash(cuts),
           "samples": [{"ref": s["text"], "hyp": hyp[s["id"]], "cer": round(fa["per_item"][0][s["id"]], 3)}
                       for s in sents[:N_SAMPLES]]}
    if h["target"] == 1:
        cs = ev.evaluate(system, "cs_practice", cuts)
        out["en_rate"] = cs["en_rate"]
        out["spk_cs"] = cs["spk"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", required=True)
    ap.add_argument("target")
    ap.add_argument("fraction", nargs="?", type=float)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):      # Persian transcripts on a cp1252 Windows console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ws = Path(a.ws).resolve()
    h = _harness(ws)
    log = Path(h["call_log"])
    used = count_calls(log)
    if used >= h["budget"]:
        print(f"measure budget used up ({used}/{h['budget']})")
        return 2
    t = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:   # counted even if the call dies before it finishes
        f.write(json.dumps({"t": t, "attempt": True, "target": a.target, "fraction_arg": a.fraction},
                           ensure_ascii=False) + "\n")
    r = _measure(ws, a.target, a.fraction, h)
    rec = {"t": t, "result": True, "sec": round(time.time() - t, 1), "target": a.target, "fraction_arg": a.fraction,
           **{k: r.get(k) for k in ("cer", "spk", "en_rate", "params", "fraction", "n_capped", "hash")}}
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    en = f"   English words kept {100 * r['en_rate']:.1f}%" if r.get("en_rate") is not None else ""
    print(f"CER {100 * r['cer']:.2f}%   speaker similarity {r['spk']:.3f}{en}   params {r['params']:,}   "
          f"fraction {r['fraction']:.4f}   clips stopped at the length cap {r.get('n_capped', 0)}   "
          f"(call {used + 1}/{h['budget']})")
    for s in r["samples"]:
        print(f"- cer {s['cer']:.3f}\n  ref: {s['ref']}\n  hyp: {s['hyp']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
