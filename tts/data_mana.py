"""ManaTTS (CC0) splits for the Persian TTS experiment: dev (5 clips, ~30 s), test (100), pool (>= 10 min).

One parquet shard, chosen by seed (part 67), read with `python -I`. Only rows whose transcript
match quality is HIGH are eligible. Selected clips are written as 44.1 kHz wavs under
data/raw/manatts/clips/. splits.json (committed) holds ids, texts, durations and G2P IPA.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from tts.g2p_fa import has_digits_or_latin

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "manatts"
SHARD = RAW / "dataset_part_067.parquet"
CLIPS = RAW / "clips"
SPLITS = Path(__file__).resolve().parent / "artifacts" / "splits.json"
SEED = 20261218
MAX_TOK = 400


def ensure_free(gb_needed: float, path: str = "C:/") -> None:
    free = shutil.disk_usage(path).free / 1e9
    if free - gb_needed < 2:
        raise RuntimeError(f"only {free:.1f} GB free; {gb_needed:.1f} GB needed would leave < 2 GB")


def select_splits(rows: list[dict], seed: int = SEED, tok_len=None) -> dict:
    """rows: dicts with id, text, dur (s) and optional quality. tok_len(text) -> model tokens."""
    ok = [r for r in rows
          if r.get("quality", "HIGH") == "HIGH" and r["text"].strip()
          and not has_digits_or_latin(r["text"])]
    order = np.random.default_rng(seed).permutation(len(ok))
    ok = [ok[i] for i in order]
    fits: dict[str, bool] = {}

    def fit(r):  # length cap, evaluated lazily (G2P is slow)
        if tok_len is None:
            return True
        if r["id"] not in fits:
            fits[r["id"]] = tok_len(r["text"]) <= MAX_TOK
        return fits[r["id"]]

    dev = []
    for r in ok:
        if len(dev) == 5:
            break
        if 5 <= r["dur"] <= 8 and fit(r):
            dev.append(r)
    taken = {r["id"] for r in dev}
    seen_text = {r["text"].strip() for r in dev}
    test = []
    for r in ok:
        if len(test) == 100:
            break
        if r["id"] not in taken and 3 <= r["dur"] <= 12 and r["text"].strip() not in seen_text and fit(r):
            test.append(r)
            seen_text.add(r["text"].strip())
    taken |= {r["id"] for r in test}
    pool, total = [], 0.0
    for r in ok:
        if total >= 600:
            break
        if r["id"] in taken or r["text"].strip() in seen_text or not fit(r):
            continue
        pool.append(r)
        seen_text.add(r["text"].strip())
        total += r["dur"]
    if len(dev) < 5 or len(test) < 100 or total < 600:
        raise RuntimeError("not enough eligible rows for the splits")
    return {"dev": [r["id"] for r in dev], "test": [r["id"] for r in test], "pool": [r["id"] for r in pool]}


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def load_clip(id: str, sr: int) -> np.ndarray:
    import soundfile as sf

    x, sr_in = sf.read(CLIPS / f"{id}.wav", dtype="float32")
    return _resample(x, sr_in, sr)


def split_items(name: str) -> list[dict]:
    """[{id, text, ipa (list[str]), dur}] for 'dev', 'test' or 'pool'."""
    d = json.loads(SPLITS.read_text(encoding="utf-8"))
    return d["items"][name]


def build() -> dict:
    """Read the shard (run under python -I), select, write clips + splits.json."""
    import pyarrow.parquet as pq
    import soundfile as sf

    from tts.g2p_fa import g2p

    meta = pq.read_table(SHARD, columns=["file name", "transcript", "duration", "match quality"]).to_pylist()
    rows = [{"id": m["file name"].removesuffix(".wav"), "text": m["transcript"].strip(),
             "dur": float(m["duration"]), "quality": m["match quality"]} for m in meta]
    ipa_cache: dict[str, list[str]] = {}

    def ipa(text):
        if text not in ipa_cache:
            ipa_cache[text] = g2p(text)
        return ipa_cache[text]

    # G2P only where needed: cap check is applied to candidates in seeded order
    s = select_splits(rows, tok_len=lambda t: len(ipa(t)))
    by = {r["id"]: r for r in rows}
    wanted = {i for k in s for i in s[k]}
    ensure_free(len(wanted) * 12 * 44100 * 2 / 1e9)
    CLIPS.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(SHARD)  # stream in small batches: the shard's audio is ~2.6 GB decoded
    for batch in pf.iter_batches(batch_size=16, columns=["file name", "audio", "samplerate"]):
        names = batch.column(0).to_pylist()
        for k, name in enumerate(names):
            i = name.removesuffix(".wav")
            if i in wanted:
                a = batch.column(1)[k].values.to_numpy(zero_copy_only=False).astype(np.float32)
                sf.write(CLIPS / f"{i}.wav", a, int(batch.column(2)[k].as_py()), subtype="PCM_16")
        del batch
    items = {k: [{"id": i, "text": by[i]["text"], "dur": by[i]["dur"], "ipa": ipa(by[i]["text"])} for i in s[k]]
             for k in s}
    out = {"source": "MahtaFetrat/Mana-TTS rev 698f7f7b, dataset_part_067.parquet (CC0)", "seed": SEED,
           "rule": "HIGH match quality, no digits/Latin, <= 400 G2P tokens; dev 5 clips of 5-8 s; "
                   "test 100 clips of 3-12 s; pool >= 600 s; disjoint ids and texts",
           "totals_s": {k: round(sum(by[i]["dur"] for i in s[k]), 1) for k in s},
           "ids": s, "items": items}
    SPLITS.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    o = build()
    print(o["totals_s"], {k: len(v) for k, v in o["ids"].items()})
    for it in o["items"]["dev"]:
        print(it["id"], round(it["dur"], 1), it["text"], "->", "".join(it["ipa"]))
