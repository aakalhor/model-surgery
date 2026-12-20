"""Harness side of tools/measure.py: the ONLY path that runs audio through a modified model.
Capped at the workspace's budget; every call is appended to a log outside the workspace."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

from tts.eval.asr import _norm_fa


def _harness(ws: Path) -> dict:
    return json.loads((ws / "tools" / "_harness.json").read_text(encoding="utf-8"))


def _cuts_from(ws: Path, target: str, frac: float | None):
    """Return a function (state, cfg) -> (state, cfg)."""
    from whisper_shrink import load

    p = Path(target)
    if p.suffix == ".json":
        cuts = json.loads(p.read_text(encoding="utf-8"))
        return lambda s, c: load.apply_cuts(s, c, cuts)
    if frac is None:
        raise SystemExit("give a fraction: measure.py shrink.py 0.5")
    spec = importlib.util.spec_from_file_location(f"editor_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(p.parent))
    spec.loader.exec_module(mod)
    return lambda s, c: mod.shrink(s, copy.deepcopy(c), frac)


def measure_tag(ws: Path, target: str, frac: float | None) -> str:
    """Cache key: the target, plus (for a shrink.py) cuts.json and every workspace module it may import."""
    h = hashlib.sha256(Path(target).read_bytes() + str(frac).encode())
    if Path(target).suffix == ".py":
        ws = Path(ws)
        for p in sorted([*ws.glob("*.py"), *ws.glob("*.json")]):
            h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:12]


def _measure(ws: Path, target: str, frac: float | None) -> dict:
    import torch

    from whisper_shrink import data, eval as ev, load

    state, cfg = load.load_full()
    n0 = load.count_params(state)
    s2, c2 = _cuts_from(ws, target, frac)(state, cfg)
    del state
    n = load.count_params(s2)
    sw = load.load_shrunk(s2, c2)
    items = data.practice_items()
    tag = measure_tag(ws, target, frac)
    r = ev.score_set(sw, items, f"measure/{tag}")
    samples = [{"ref": x["text"], "hyp": r["hyp"][x["id"]], "cer": round(r["per_item"][x["id"]], 3)}
               for x in items[:10]]
    del sw, s2
    torch.cuda.empty_cache()
    return {"cer": r["cer"], "wer": r["wer"], "params": n, "fraction": n / n0, "samples": samples, "hash": tag}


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
    used = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
    if used >= h["budget"]:
        print(f"measure budget used up ({used}/{h['budget']})")
        return 2
    t = time.time()
    r = _measure(ws, a.target, a.fraction)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": t, "sec": round(time.time() - t, 1), "target": a.target, "fraction_arg": a.fraction,
                            "cer": r["cer"], "wer": r["wer"], "params": r["params"], "fraction": r["fraction"],
                            "hash": r.get("hash")}, ensure_ascii=False) + "\n")
    print(f"CER {100 * r['cer']:.2f}%   WER {100 * r['wer']:.2f}%   params {r['params']:,}   "
          f"fraction {r['fraction']:.4f}   (call {used + 1}/{h['budget']})")
    for s in r["samples"]:
        print(f"- cer {s['cer']:.3f}\n  ref: {s['ref']}\n  hyp: {s['hyp']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
